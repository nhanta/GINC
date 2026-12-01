#include <cmath>
#include <cuda.h>
#include <cuda_runtime.h>
#include <torch/extension.h>
#include <vector>

/* ============================================================
   Device utilities
   ============================================================ */

__device__ float logsumexp_device(const float* vec, int length) {
    float max_val = -1e30f;
    for (int i = 0; i < length; ++i)
        if (vec[i] > max_val) max_val = vec[i];

    float sum_exp = 0.0f;
    for (int i = 0; i < length; ++i)
        sum_exp += expf(vec[i] - max_val);

    return max_val + logf(sum_exp + 1e-10f);
}

/* Block-wide tree reductions over exactly k threads.
   Every thread of the block must call these: they contain __syncthreads().
   Each one leaves the shared buffer free for the next call. */

__device__ inline float block_reduce_sum(float val, float *s, int k, int tid) {
  s[tid] = val;
  __syncthreads();
  for (int stride = 1; stride < k; stride *= 2) {
    if ((tid % (2 * stride)) == 0 && tid + stride < k)
      s[tid] += s[tid + stride];
    __syncthreads();
  }
  const float total = s[0];
  __syncthreads();
  return total;
}

__device__ inline float block_logsumexp(float val, float *s, int k, int tid) {
  s[tid] = val;
  __syncthreads();
  for (int stride = 1; stride < k; stride *= 2) {
    if ((tid % (2 * stride)) == 0 && tid + stride < k)
      s[tid] = fmaxf(s[tid], s[tid + stride]);
    __syncthreads();
  }
  const float mx = s[0];
  __syncthreads();

  s[tid] = expf(val - mx);
  __syncthreads();
  for (int stride = 1; stride < k; stride *= 2) {
    if ((tid % (2 * stride)) == 0 && tid + stride < k)
      s[tid] += s[tid + stride];
    __syncthreads();
  }
  const float sm = s[0];
  __syncthreads();

  return mx + logf(sm + 1e-10f);
}

/* ============================================================
   HMM forward kernel (log-alpha only)
   ============================================================
   Inputs
   ------
   log_emission   : [B, d, k]
   log_T_all      : [d-1, k, k]
   log_alpha_init : [B, k]

   Outputs
   -------
   log_alpha_out  : [B, d, k]
   ============================================================ */

__global__ void hmm_forward_alpha_kernel(
    const float *__restrict__ log_emission, const float *__restrict__ log_T_all,
    const float *__restrict__ log_alpha_init, float *__restrict__ log_alpha_out,
    int B, int k, int d) {
  int b = blockIdx.x;
  int t = threadIdx.x;

  if (b >= B || t >= k)
    return;

  extern __shared__ float s_alpha[];
  float *s_alpha_prev = s_alpha;     // [k]
  float *s_alpha_next = s_alpha + k; // [k]

  /* ===================== locus 0 ===================== */
  float loga = log_alpha_init[b * k + t] + log_emission[b * d * k + 0 * k + t];

  s_alpha_prev[t] = loga;
  log_alpha_out[b * d * k + 0 * k + t] = loga;
  __syncthreads();

  /* ===================== forward ===================== */
  for (int j = 1; j < d; ++j) {

    float temp[1000]; // assume k <= 1000
    for (int i = 0; i < k; ++i) {
      temp[i] = s_alpha_prev[i] + log_T_all[(j - 1) * k * k + i * k + t];
    }

    loga = logsumexp_device(temp, k) + log_emission[b * d * k + j * k + t];

    s_alpha_next[t] = loga;
    log_alpha_out[b * d * k + j * k + t] = loga;
    __syncthreads();

    // swap buffers
    float *tmp = s_alpha_prev;
    s_alpha_prev = s_alpha_next;
    s_alpha_next = tmp;
    __syncthreads();
  }
}

std::vector<torch::Tensor>
hmm_forward_cuda(torch::Tensor log_emission,  // [B, k, d]
                 torch::Tensor log_T_all,     // [d-1, k, k]
                 torch::Tensor log_alpha_init // [B, k]
) {
  const auto B = log_emission.size(0);
  const auto k = log_emission.size(1);
  const auto d = log_emission.size(2);

  // -> [B, d, k]
  log_emission = log_emission.permute({0, 2, 1}).contiguous();

  auto log_alpha_out = torch::zeros({B, d, k}, log_emission.options());

  const int threads = k;
  const int blocks = B;
  const size_t shared_mem = 2 * k * sizeof(float);

  hmm_forward_alpha_kernel<<<blocks, threads, shared_mem>>>(
      log_emission.data_ptr<float>(), log_T_all.data_ptr<float>(),
      log_alpha_init.data_ptr<float>(), log_alpha_out.data_ptr<float>(), B, k,
      d);

  return {log_alpha_out};
}

/* ============================================================
   HMM backward (matches torch.autograd.Function dense transition)
   One CUDA block per (batch b, destination state t).
   Threads: i = 0 .. k-1 (source state). Softmax over i for each (b,t).

   grad_prev[b,i] += grad_curr[b,t] * softmax_i( log_alpha[b,j-1,i] + log_T[j-1,i,t] )

   d/dlog_T[i,t] += sum_b grad_curr[b,t] * p[b,i,t]
   ============================================================ */

__global__ void hmm_backward_step_kernel(
    const float *__restrict__ log_alpha,
    const float *__restrict__ log_T_all, float *__restrict__ g,
    float *__restrict__ grad_log_T_all, int B, int d, int k, int j,
    bool accumulate_grad_T) {

  const int bt = blockIdx.x;
  const int b = bt / k;
  const int t = bt % k;
  if (b >= B)
    return;

  extern __shared__ float s_logits[];
  const int tid = threadIdx.x;
  if (tid >= k)
    return;

  const int alpha_base = b * d * k + (j - 1) * k;
  const int T_base = (j - 1) * k * k;
  s_logits[tid] =
      log_alpha[alpha_base + tid] + log_T_all[T_base + tid * k + t];
  __syncthreads();

  float mx = -1e30f;
  if (tid == 0) {
    for (int i = 0; i < k; ++i) {
      const float v = s_logits[i];
      if (v > mx)
        mx = v;
    }
    s_logits[k] = mx; // stash max in tail (need k+1 shared floats)
  }
  __syncthreads();
  mx = s_logits[k];

  float ev = expf(s_logits[tid] - mx);
  s_logits[tid] = ev;
  __syncthreads();

  float sm = 0.f;
  if (tid == 0) {
    for (int i = 0; i < k; ++i)
      sm += s_logits[i];
    s_logits[k] = sm;
  }
  __syncthreads();
  sm = s_logits[k];

  const float p = s_logits[tid] / (sm + 1e-10f);
  const float gc = g[b * d * k + j * k + t];

  atomicAdd(&g[b * d * k + (j - 1) * k + tid], gc * p);

  if (accumulate_grad_T) {
    atomicAdd(&grad_log_T_all[T_base + tid * k + t], gc * p);
  }
}

std::vector<torch::Tensor>
hmm_backward_cuda(torch::Tensor log_alpha, torch::Tensor log_T_all,
                    torch::Tensor grad_log_alpha, bool need_grad_emission,
                    bool need_grad_log_T) {

  TORCH_CHECK(log_alpha.is_cuda(), "hmm_backward_cuda: log_alpha must be CUDA");
  TORCH_CHECK(log_T_all.is_cuda(), "hmm_backward_cuda: log_T_all must be CUDA");
  TORCH_CHECK(grad_log_alpha.is_cuda(),
              "hmm_backward_cuda: grad_log_alpha must be CUDA");
  TORCH_CHECK(log_alpha.dim() == 3, "log_alpha must be B,D,K");
  TORCH_CHECK(log_T_all.dim() == 3, "log_T_all must be D-1,K,K");

  if (!need_grad_emission && !need_grad_log_T) {
    return std::vector<torch::Tensor>{
        torch::Tensor(),
        torch::Tensor(),
    };
  }

  const auto B = log_alpha.size(0);
  const auto d = log_alpha.size(1);
  const auto k = log_alpha.size(2);
  TORCH_CHECK(log_T_all.size(1) == k && log_T_all.size(2) == k,
              "log_T_all K mismatch");
  TORCH_CHECK((int64_t)log_T_all.size(0) == d - 1, "log_T_all D-1 mismatch");
  TORCH_CHECK(k <= 1024, "hmm_backward_cuda: K must be <= 1024");

  auto g = grad_log_alpha.clone().contiguous();

  torch::Tensor grad_emit =
      need_grad_emission
          ? torch::zeros({B, d, k}, log_alpha.options())
          : torch::Tensor();

  torch::Tensor grad_T =
      need_grad_log_T ? torch::zeros_like(log_T_all) : torch::Tensor();

  const int blocks_bt = B * k;
  const int threads_k = k;
  const size_t shmem = (k + 1) * sizeof(float);

  for (int j = (int)d - 1; j >= 1; --j) {
    if (need_grad_emission) {
      grad_emit.narrow(1, j, 1).add_(g.narrow(1, j, 1));
    }

    // When !need_grad_log_T the kernel never writes grad_T; pass a harmless pointer.
    float *grad_T_ptr =
        need_grad_log_T ? grad_T.data_ptr<float>()
                        : log_alpha.data_ptr<float>();

    hmm_backward_step_kernel<<<blocks_bt, threads_k, shmem>>>(
        log_alpha.data_ptr<float>(), log_T_all.data_ptr<float>(),
        g.data_ptr<float>(), grad_T_ptr, (int)B, (int)d, (int)k, j,
        need_grad_log_T);
  }

  if (need_grad_emission) {
    grad_emit.narrow(1, 0, 1).add_(g.narrow(1, 0, 1));
  }

  torch::Tensor grad_log_emission =
      need_grad_emission ? grad_emit.permute({0, 2, 1}).contiguous()
                         : torch::Tensor();

  std::vector<torch::Tensor> out;
  out.push_back(grad_log_emission);
  out.push_back(need_grad_log_T ? grad_T : torch::Tensor());
  return out;
}

/* ============================================================
   HMM backward messages (beta), Li-Stephens structured form.

   The transition T_j(k -> k') = jump_j + stay_j * 1[k == k'] is diagonal
   plus rank one, so the message passing costs O(K) per locus instead of the
   O(K^2) of the dense path, and no [d-1, k, k] table is needed.

       u_{k,j+1} = e_{k,j+1} * beta_{k,j+1}
       beta_{k,j} = stay_j * u_{k,j+1} + jump_j * sum_k' u_{k',j+1}

   Emission of locus j+1 enters before the transition here, whereas the
   forward pass applies it after. beta_{k,d-1} = 1, i.e. log beta = 0.

   One block per batch element, exactly k threads, sequential over loci.
   ============================================================ */

__global__ void hmm_beta_forward_kernel(
    const float *__restrict__ log_emission, // [B, d, k]
    const float *__restrict__ log_stay,     // [d-1]
    const float *__restrict__ log_jump,     // [d-1]
    float *__restrict__ log_beta_out,       // [B, d, k]
    int B, int k, int d) {
  const int b = blockIdx.x;
  const int t = threadIdx.x;
  if (b >= B)
    return;

  extern __shared__ float s[];

  // 64-bit indexing: B * d * k overflows int32 on long blocks.
  const long long base = (long long)b * d * k + t;

  float beta = 0.0f;
  log_beta_out[base + (long long)(d - 1) * k] = beta;

  for (int j = d - 2; j >= 0; --j) {
    const float u = log_emission[base + (long long)(j + 1) * k] + beta;
    const float S = block_logsumexp(u, s, k, t);

    const float a = log_stay[j] + u;
    const float c = log_jump[j] + S;
    const float m = fmaxf(a, c);
    beta = m + logf(expf(a - m) + expf(c - m));

    log_beta_out[base + (long long)j * k] = beta;
  }
}

/* Gradient of the beta recursion.

   With out_{k,j} = logaddexp(a_{k,j}, c_j), a = log_stay_j + u_k,
   c = log_jump_j + S, and sigma_a + sigma_c = 1:

       dL/du_k      = g_{k,j} sigma_a,k + (sum_i g_{i,j} sigma_c,i) softmax(u)_k
       dL/dlog_stay = sum_k g_{k,j} sigma_a,k
       dL/dlog_jump = sum_k g_{k,j} sigma_c,k

   beta_j depends on beta_{j+1}, so the gradient sweep runs with increasing j:
   the incoming gradient at locus j is complete before it feeds locus j+1. */

__global__ void hmm_beta_backward_kernel(
    const float *__restrict__ log_emission, // [B, d, k]
    const float *__restrict__ log_beta,     // [B, d, k]
    const float *__restrict__ log_stay,     // [d-1]
    const float *__restrict__ log_jump,     // [d-1]
    float *__restrict__ g,                  // [B, d, k], seeded with grad
    float *__restrict__ grad_emission,      // [B, d, k]
    float *__restrict__ grad_log_stay,      // [d-1]
    float *__restrict__ grad_log_jump,      // [d-1]
    int B, int k, int d, bool need_grad_rate) {
  const int b = blockIdx.x;
  const int t = threadIdx.x;
  if (b >= B)
    return;

  extern __shared__ float s[];

  // 64-bit indexing: B * d * k overflows int32 on long blocks.
  const long long base = (long long)b * d * k + t;

  for (int j = 0; j <= d - 2; ++j) {
    const long long idx_curr = base + (long long)j * k;
    const long long idx_next = base + (long long)(j + 1) * k;
    const float u = log_emission[idx_next] + log_beta[idx_next];
    const float S = block_logsumexp(u, s, k, t);

    const float out = log_beta[idx_curr];
    const float sig_a = expf(log_stay[j] + u - out);
    const float sig_c = expf(log_jump[j] + S - out);

    const float gc = g[idx_curr];
    const float g_a = gc * sig_a;
    const float g_c = gc * sig_c;

    const float dS = block_reduce_sum(g_c, s, k, t);
    const float dU = g_a + dS * expf(u - S);

    // Each thread owns state t of batch b, so these need no atomics.
    g[idx_next] += dU;
    grad_emission[idx_next] += dU;

    if (need_grad_rate) {
      const float sum_a = block_reduce_sum(g_a, s, k, t);
      if (t == 0) {
        atomicAdd(&grad_log_stay[j], sum_a);
        atomicAdd(&grad_log_jump[j], dS);
      }
    }
  }
}

std::vector<torch::Tensor>
hmm_beta_forward_cuda(torch::Tensor log_emission, // [B, k, d]
                      torch::Tensor log_stay,     // [d-1]
                      torch::Tensor log_jump      // [d-1]
) {
  TORCH_CHECK(log_emission.is_cuda(),
              "hmm_beta_forward_cuda: log_emission must be CUDA");
  TORCH_CHECK(log_emission.dim() == 3, "log_emission must be B,K,D");
  TORCH_CHECK(log_emission.scalar_type() == torch::kFloat32,
              "hmm_beta_forward_cuda: float32 only");

  const auto B = log_emission.size(0);
  const auto k = log_emission.size(1);
  const auto d = log_emission.size(2);
  TORCH_CHECK(k <= 1024, "hmm_beta_forward_cuda: K must be <= 1024");
  TORCH_CHECK(log_stay.numel() == d - 1, "log_stay must have D-1 entries");
  TORCH_CHECK(log_jump.numel() == d - 1, "log_jump must have D-1 entries");

  // -> [B, d, k]
  auto emis = log_emission.permute({0, 2, 1}).contiguous();
  auto stay_c = log_stay.contiguous();
  auto jump_c = log_jump.contiguous();
  auto log_beta = torch::zeros({B, d, k}, emis.options());

  const size_t shared_mem = k * sizeof(float);
  hmm_beta_forward_kernel<<<(int)B, (int)k, shared_mem>>>(
      emis.data_ptr<float>(), stay_c.data_ptr<float>(),
      jump_c.data_ptr<float>(), log_beta.data_ptr<float>(), (int)B, (int)k,
      (int)d);

  return {log_beta};
}

std::vector<torch::Tensor>
hmm_beta_backward_cuda(torch::Tensor log_emission, // [B, k, d]
                       torch::Tensor log_beta,     // [B, d, k]
                       torch::Tensor log_stay,     // [d-1]
                       torch::Tensor log_jump,     // [d-1]
                       torch::Tensor grad_log_beta, // [B, d, k]
                       bool need_grad_rate) {
  TORCH_CHECK(log_beta.is_cuda(), "hmm_beta_backward_cuda: log_beta must be CUDA");
  TORCH_CHECK(grad_log_beta.is_cuda(),
              "hmm_beta_backward_cuda: grad_log_beta must be CUDA");
  TORCH_CHECK(log_emission.scalar_type() == torch::kFloat32,
              "hmm_beta_backward_cuda: float32 only");

  const auto B = log_beta.size(0);
  const auto d = log_beta.size(1);
  const auto k = log_beta.size(2);
  TORCH_CHECK(k <= 1024, "hmm_beta_backward_cuda: K must be <= 1024");

  auto emis = log_emission.permute({0, 2, 1}).contiguous(); // [B, d, k]
  auto beta_c = log_beta.contiguous();
  auto stay_c = log_stay.contiguous();
  auto jump_c = log_jump.contiguous();
  auto g = grad_log_beta.contiguous().clone();
  auto grad_emit = torch::zeros({B, d, k}, emis.options());
  auto grad_stay = torch::zeros({d - 1}, emis.options());
  auto grad_jump = torch::zeros({d - 1}, emis.options());

  const size_t shared_mem = k * sizeof(float);
  hmm_beta_backward_kernel<<<(int)B, (int)k, shared_mem>>>(
      emis.data_ptr<float>(), beta_c.data_ptr<float>(),
      stay_c.data_ptr<float>(), jump_c.data_ptr<float>(), g.data_ptr<float>(),
      grad_emit.data_ptr<float>(), grad_stay.data_ptr<float>(),
      grad_jump.data_ptr<float>(), (int)B, (int)k, (int)d, need_grad_rate);

  // back to the [B, k, d] layout of the incoming log_emission
  auto grad_log_emission = grad_emit.permute({0, 2, 1}).contiguous();

  return {grad_log_emission, grad_stay, grad_jump};
}

/* ============================================================
   HMM forward messages (alpha), Li-Stephens structured O(K).

   Exact rewrite of the dense path for
       T_j(k' -> k) = jump_j + stay_j * 1[k' == k]:

       S_j = sum_k alpha_{k,j}
       alpha_{k,j+1} = e_{k,j+1} * (stay_j * alpha_{k,j} + jump_j * S_j)

   In log space:
       pred = logaddexp(log_stay + log_alpha, log_jump + logsumexp(log_alpha))
       log_alpha_next = pred + log_emission_next

   No (d-1, k, k) transition table. One block per batch row.
   ============================================================ */

__global__ void hmm_alpha_forward_kernel(
    const float *__restrict__ log_emission,   // [B, d, k]
    const float *__restrict__ log_stay,       // [d-1]
    const float *__restrict__ log_jump,       // [d-1]
    const float *__restrict__ log_alpha_init, // [B, k]
    float *__restrict__ log_alpha_out,        // [B, d, k]
    int B, int k, int d) {
  const int b = blockIdx.x;
  const int t = threadIdx.x;
  if (b >= B)
    return;

  extern __shared__ float s[];
  const long long base = (long long)b * d * k + t;

  float alpha = log_alpha_init[b * k + t] + log_emission[base];
  log_alpha_out[base] = alpha;

  for (int j = 0; j <= d - 2; ++j) {
    const float S = block_logsumexp(alpha, s, k, t);
    const float a = log_stay[j] + alpha;
    const float c = log_jump[j] + S;
    const float m = fmaxf(a, c);
    const float pred = m + logf(expf(a - m) + expf(c - m));
    alpha = pred + log_emission[base + (long long)(j + 1) * k];
    log_alpha_out[base + (long long)(j + 1) * k] = alpha;
  }
}

/* Adjoint of the structured alpha recursion.

   For the step alpha_{j+1} = emission_{j+1} + logaddexp(stay+alpha_j, jump+S_j):
       dL/d emission_{j+1} = g_{j+1}
       dL/d alpha_j        = g_{j+1}*sig_a + (sum_i g_{i,j+1}*sig_c_i)*softmax(alpha_j)
       dL/d log_stay       = sum_k g_{k,j+1}*sig_a_k
       dL/d log_jump       = sum_k g_{k,j+1}*sig_c_k

   Sweep j = d-2 .. 0 so g_{j+1} is final before contributing to g_j. */

__global__ void hmm_alpha_backward_kernel(
    const float *__restrict__ log_emission, // [B, d, k]
    const float *__restrict__ log_alpha,    // [B, d, k]
    const float *__restrict__ log_stay,     // [d-1]
    const float *__restrict__ log_jump,     // [d-1]
    float *__restrict__ g,                  // [B, d, k], seeded with upstream grad
    float *__restrict__ grad_emission,      // [B, d, k]
    float *__restrict__ grad_log_stay,      // [d-1]
    float *__restrict__ grad_log_jump,      // [d-1]
    int B, int k, int d, bool need_grad_rate) {
  const int b = blockIdx.x;
  const int t = threadIdx.x;
  if (b >= B)
    return;

  extern __shared__ float s[];
  const long long base = (long long)b * d * k + t;

  for (int j = d - 2; j >= 0; --j) {
    const long long idx_curr = base + (long long)j * k;
    const long long idx_next = base + (long long)(j + 1) * k;

    const float alpha_curr = log_alpha[idx_curr];
    const float S = block_logsumexp(alpha_curr, s, k, t);

    // pred = log_alpha_next - emission_next
    const float pred = log_alpha[idx_next] - log_emission[idx_next];
    const float sig_a = expf(log_stay[j] + alpha_curr - pred);
    const float sig_c = expf(log_jump[j] + S - pred);

    const float gc = g[idx_next];
    grad_emission[idx_next] += gc;

    const float g_a = gc * sig_a;
    const float g_c = gc * sig_c;
    const float dS = block_reduce_sum(g_c, s, k, t);
    const float d_alpha = g_a + dS * expf(alpha_curr - S);
    g[idx_curr] += d_alpha;

    if (need_grad_rate) {
      const float sum_a = block_reduce_sum(g_a, s, k, t);
      if (t == 0) {
        atomicAdd(&grad_log_stay[j], sum_a);
        atomicAdd(&grad_log_jump[j], dS);
      }
    }
  }

  // Locus 0: log_alpha_0 = log_init + log_emission_0
  grad_emission[base] += g[base];
}

std::vector<torch::Tensor>
hmm_alpha_forward_cuda(torch::Tensor log_emission,   // [B, k, d]
                       torch::Tensor log_stay,       // [d-1]
                       torch::Tensor log_jump,       // [d-1]
                       torch::Tensor log_alpha_init  // [B, k]
) {
  TORCH_CHECK(log_emission.is_cuda(),
              "hmm_alpha_forward_cuda: log_emission must be CUDA");
  TORCH_CHECK(log_emission.dim() == 3, "log_emission must be B,K,D");
  TORCH_CHECK(log_emission.scalar_type() == torch::kFloat32,
              "hmm_alpha_forward_cuda: float32 only");

  const auto B = log_emission.size(0);
  const auto k = log_emission.size(1);
  const auto d = log_emission.size(2);
  TORCH_CHECK(k <= 1024, "hmm_alpha_forward_cuda: K must be <= 1024");
  TORCH_CHECK(log_stay.numel() == d - 1, "log_stay must have D-1 entries");
  TORCH_CHECK(log_jump.numel() == d - 1, "log_jump must have D-1 entries");
  TORCH_CHECK(log_alpha_init.sizes() == torch::IntArrayRef({B, k}),
              "log_alpha_init must be B,K");

  auto emis = log_emission.permute({0, 2, 1}).contiguous();
  auto stay_c = log_stay.contiguous();
  auto jump_c = log_jump.contiguous();
  auto init_c = log_alpha_init.contiguous();
  auto log_alpha = torch::empty({B, d, k}, emis.options());

  const size_t shared_mem = k * sizeof(float);
  hmm_alpha_forward_kernel<<<(int)B, (int)k, shared_mem>>>(
      emis.data_ptr<float>(), stay_c.data_ptr<float>(),
      jump_c.data_ptr<float>(), init_c.data_ptr<float>(),
      log_alpha.data_ptr<float>(), (int)B, (int)k, (int)d);

  return {log_alpha};
}

std::vector<torch::Tensor>
hmm_alpha_backward_cuda(torch::Tensor log_emission,    // [B, k, d]
                        torch::Tensor log_alpha,       // [B, d, k]
                        torch::Tensor log_stay,        // [d-1]
                        torch::Tensor log_jump,        // [d-1]
                        torch::Tensor grad_log_alpha,  // [B, d, k]
                        bool need_grad_rate) {
  TORCH_CHECK(log_alpha.is_cuda(), "hmm_alpha_backward_cuda: log_alpha must be CUDA");
  TORCH_CHECK(grad_log_alpha.is_cuda(),
              "hmm_alpha_backward_cuda: grad_log_alpha must be CUDA");
  TORCH_CHECK(log_emission.scalar_type() == torch::kFloat32,
              "hmm_alpha_backward_cuda: float32 only");

  const auto B = log_alpha.size(0);
  const auto d = log_alpha.size(1);
  const auto k = log_alpha.size(2);
  TORCH_CHECK(k <= 1024, "hmm_alpha_backward_cuda: K must be <= 1024");

  auto emis = log_emission.permute({0, 2, 1}).contiguous();
  auto alpha_c = log_alpha.contiguous();
  auto stay_c = log_stay.contiguous();
  auto jump_c = log_jump.contiguous();
  auto g = grad_log_alpha.contiguous().clone();
  auto grad_emit = torch::zeros({B, d, k}, emis.options());
  auto grad_stay = torch::zeros({d - 1}, emis.options());
  auto grad_jump = torch::zeros({d - 1}, emis.options());

  const size_t shared_mem = k * sizeof(float);
  hmm_alpha_backward_kernel<<<(int)B, (int)k, shared_mem>>>(
      emis.data_ptr<float>(), alpha_c.data_ptr<float>(),
      stay_c.data_ptr<float>(), jump_c.data_ptr<float>(), g.data_ptr<float>(),
      grad_emit.data_ptr<float>(), grad_stay.data_ptr<float>(),
      grad_jump.data_ptr<float>(), (int)B, (int)k, (int)d, need_grad_rate);

  // Upstream may also need dL/d log_alpha_init = g[:,0,:] after the sweep.
  auto grad_init = g.narrow(/*dim=*/1, /*start=*/0, /*length=*/1).squeeze(1).contiguous();
  auto grad_log_emission = grad_emit.permute({0, 2, 1}).contiguous();

  return {grad_log_emission, grad_stay, grad_jump, grad_init};
}