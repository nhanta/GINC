from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension

setup(
    name='hmm_forward',
    ext_modules=[
        CUDAExtension(
            name='hmm_forward',
            sources=['hmm_forward.cpp', 'hmm_forward_kernel.cu'],
        )
    ],
    cmdclass={'build_ext': BuildExtension}
)
