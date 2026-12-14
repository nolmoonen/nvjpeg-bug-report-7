# nvjpeg-bug-report-7

Demonstrates nvJPEG reading uninitialized memory when decoding progressive images.

Tested with CUDA 13.5.1 driver version 620.70.10 on Ubuntu 24.04.1.

The reproducer encodes a progressive image with nvJPEG and then decodes it. If run with the initchecker, it reports issues.

The simplest way to reproduce is to run the following:

```
docker run --gpus all --rm -it nvidia/cuda:13.5.1-devel-ubuntu22.04 sh -c 'apt-get update -y && apt-get install -y git cmake && git clone https://github.com/nolmoonen/nvjpeg-bug-report-7.git && cd nvjpeg-bug-report-7 && cmake -B build -S . && cmake --build build && compute-sanitizer --tool initcheck ./build/repro'
```

Example of the problem:
```
========= COMPUTE-SANITIZER
========= Host API memory access error at host access to 0x6d820af00 of size 776 bytes
=========     Uninitialized access to 0x6d820b200 on access by cudaMemcpy source
=========     Saved host backtrace up to driver entry point at error
=========         Host Frame: cudaMemcpyAsync [0xadd06] in repro
=========         Host Frame: libnvjpeg_0eeb5cd8a509722898ade3961f0b7e2594cbdc54 [0x227e9f] in repro
=========         Host Frame: libnvjpeg_a1e4dde9a2eb9fcc35810b86760c6c21c8b8e1d1 [0x17f542] in repro
=========         Host Frame: libnvjpeg_125692580b8a852592e92ea2462fa5f1592faf6d [0x181640] in repro
=========         Host Frame: nvjpegDecodeJpegTransferToDevice [0xd2c7f] in repro
=========         Host Frame: decode_jpeg(nvjpegImage_t&, std::vector<unsigned char, std::allocator<unsigned char> > const&, CUstream_st*) [0x391c1] in repro
=========         Host Frame: main [0x39ddd] in repro
========= 
========= Uninitialized __global__ memory read of size 4 bytes
=========     at void nvjpeg::DecodeSingleGPU::dcAcDecodeKernel<nvjpeg::DecodeSingleGPU::DcAcDecodeAdditionalArgsProg>(int, NppiSize, unsigned long, int, T1, short *, NppiSize, int, unsigned char, unsigned char)+0x2d0
=========     by thread (30,7,0) in block (0,3,0)
=========     Address 0x6d820b200
=========     Saved host backtrace up to driver entry point at kernel launch time
=========         Host Frame: cudaLaunchKernel [0xb1d77] in repro
=========         Host Frame:  [0x220ac7] in repro
=========         Host Frame: libnvjpeg_1f9ec481640bdd0eca44796a245bea71067bff1a [0x22ae31] in repro
=========         Host Frame: libnvjpeg_0eeb5cd8a509722898ade3961f0b7e2594cbdc54 [0x227c18] in repro
=========         Host Frame: libnvjpeg_a1e4dde9a2eb9fcc35810b86760c6c21c8b8e1d1 [0x17f542] in repro
=========         Host Frame: libnvjpeg_125692580b8a852592e92ea2462fa5f1592faf6d [0x181640] in repro
=========         Host Frame: nvjpegDecodeJpegTransferToDevice [0xd2c7f] in repro
=========         Host Frame: decode_jpeg(nvjpegImage_t&, std::vector<unsigned char, std::allocator<unsigned char> > const&, CUstream_st*) [0x391c1] in repro
=========         Host Frame: main [0x39ddd] in repro
```
