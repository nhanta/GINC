#include <torch/extension.h>

std::vector<torch::Tensor> hmm_forward_cuda(torch::Tensor log_emission,
                                             torch::Tensor log_T_all,
                                             torch::Tensor log_alpha_init);

std::vector<torch::Tensor>
hmm_backward_cuda(torch::Tensor log_alpha, torch::Tensor log_T_all,
                  torch::Tensor grad_log_alpha, bool need_grad_emission,
                  bool need_grad_log_T);

std::vector<torch::Tensor> hmm_beta_forward_cuda(torch::Tensor log_emission,
                                                 torch::Tensor log_stay,
                                                 torch::Tensor log_jump);

std::vector<torch::Tensor>
hmm_beta_backward_cuda(torch::Tensor log_emission, torch::Tensor log_beta,
                       torch::Tensor log_stay, torch::Tensor log_jump,
                       torch::Tensor grad_log_beta, bool need_grad_rate);

std::vector<torch::Tensor>
hmm_alpha_forward_cuda(torch::Tensor log_emission, torch::Tensor log_stay,
                       torch::Tensor log_jump, torch::Tensor log_alpha_init);

std::vector<torch::Tensor>
hmm_alpha_backward_cuda(torch::Tensor log_emission, torch::Tensor log_alpha,
                        torch::Tensor log_stay, torch::Tensor log_jump,
                        torch::Tensor grad_log_alpha, bool need_grad_rate);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("forward", &hmm_forward_cuda, "HMM Forward CUDA");
    m.def("backward", &hmm_backward_cuda,
          "HMM Backward CUDA (dense transition; matches HMMFunction.backward)");
    m.def("beta_forward", &hmm_beta_forward_cuda,
          "HMM backward messages (beta), Li-Stephens structured O(K) per locus");
    m.def("beta_backward", &hmm_beta_backward_cuda,
          "Gradient of the beta recursion w.r.t. log_emission, log_stay, log_jump");
    m.def("alpha_forward", &hmm_alpha_forward_cuda,
          "HMM forward messages (alpha), Li-Stephens structured O(K) per locus");
    m.def("alpha_backward", &hmm_alpha_backward_cuda,
          "Gradient of the structured alpha recursion");
}
