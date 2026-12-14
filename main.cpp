#include <cuda_runtime.h>
#include <nvjpeg.h>

#include <iostream>
#include <stdint.h>
#include <vector>

#define CUDA_CALL(call)                                                        \
  do {                                                                         \
    cudaError_t res_ = call;                                                   \
    if (cudaSuccess != res_) {                                                 \
      std::cout << "CUDA error at " << __FILE__ << ":" << __LINE__             \
                << "code=" << static_cast<unsigned int>(res_) << "("           \
                << cudaGetErrorString(res_) << ") \"" << #call << "\"\n";      \
      std::exit(EXIT_FAILURE);                                                 \
    }                                                                          \
  } while (0)

#define NVJPEG_CALL(call)                                                      \
  do {                                                                         \
    nvjpegStatus_t res_ = call;                                                \
    if (NVJPEG_STATUS_SUCCESS != res_) {                                       \
      std::cout << "nvJPEG error at " << __FILE__ << ":" << __LINE__           \
                << " code=" << static_cast<unsigned int>(res_) << "\n";        \
      std::exit(EXIT_FAILURE);                                                 \
    }                                                                          \
  } while (0)

void encode_image(std::vector<uint8_t> &jpeg, nvjpegImage_t &nv_image,
                  int size_x, int size_y, cudaStream_t stream) {
  nvjpegHandle_t nv_handle;
  NVJPEG_CALL(nvjpegCreateSimple(&nv_handle));

  nvjpegEncoderState_t nv_enc_state;
  NVJPEG_CALL(nvjpegEncoderStateCreate(nv_handle, &nv_enc_state, stream));

  nvjpegEncoderParams_t nv_enc_params;
  NVJPEG_CALL(nvjpegEncoderParamsCreate(nv_handle, &nv_enc_params, stream));

  NVJPEG_CALL(nvjpegEncoderParamsSetSamplingFactors(nv_enc_params,
                                                    NVJPEG_CSS_444, stream));
  NVJPEG_CALL(nvjpegEncoderParamsSetOptimizedHuffman(nv_enc_params, 0, stream));
  NVJPEG_CALL(nvjpegEncoderParamsSetEncoding(
      nv_enc_params, NVJPEG_ENCODING_PROGRESSIVE_DCT_HUFFMAN, stream));
  NVJPEG_CALL(nvjpegEncoderParamsSetQuality(nv_enc_params, 90, stream));

  NVJPEG_CALL(nvjpegEncodeImage(nv_handle, nv_enc_state, nv_enc_params,
                                &nv_image, NVJPEG_INPUT_RGB, size_x, size_y,
                                stream));
  CUDA_CALL(cudaStreamSynchronize(stream));

  size_t length{};
  NVJPEG_CALL(nvjpegEncodeRetrieveBitstream(nv_handle, nv_enc_state, nullptr,
                                            &length, stream));
  jpeg.resize(length);
  NVJPEG_CALL(nvjpegEncodeRetrieveBitstream(nv_handle, nv_enc_state,
                                            jpeg.data(), &length, stream));
  CUDA_CALL(cudaStreamSynchronize(stream));

  NVJPEG_CALL(nvjpegEncoderParamsDestroy(nv_enc_params));
  NVJPEG_CALL(nvjpegEncoderStateDestroy(nv_enc_state));
  NVJPEG_CALL(nvjpegDestroy(nv_handle));
}

void decode_jpeg(nvjpegImage_t &nv_image, const std::vector<uint8_t> &jpeg,
                 cudaStream_t stream) {
  nvjpegHandle_t nv_handle;
  NVJPEG_CALL(nvjpegCreateSimple(&nv_handle));

  nvjpegJpegDecoder_t nvjpeg_decoder{};
  NVJPEG_CALL(nvjpegDecoderCreate(nv_handle, NVJPEG_BACKEND_GPU_HYBRID,
                                  &nvjpeg_decoder));
  nvjpegJpegState_t nvjpeg_decoupled_state;
  NVJPEG_CALL(nvjpegDecoderStateCreate(nv_handle, nvjpeg_decoder,
                                       &nvjpeg_decoupled_state));

  nvjpegBufferPinned_t pinned_buffer;
  NVJPEG_CALL(nvjpegBufferPinnedCreate(nv_handle, nullptr, &pinned_buffer));
  nvjpegBufferDevice_t device_buffer;
  NVJPEG_CALL(nvjpegBufferDeviceCreate(nv_handle, nullptr, &device_buffer));

  nvjpegJpegStream_t jpeg_stream;
  NVJPEG_CALL(nvjpegJpegStreamCreate(nv_handle, &jpeg_stream));

  nvjpegDecodeParams_t nvjpeg_decode_params;
  NVJPEG_CALL(nvjpegDecodeParamsCreate(nv_handle, &nvjpeg_decode_params));

  NVJPEG_CALL(
      nvjpegStateAttachPinnedBuffer(nvjpeg_decoupled_state, pinned_buffer));
  NVJPEG_CALL(
      nvjpegStateAttachDeviceBuffer(nvjpeg_decoupled_state, device_buffer));
  NVJPEG_CALL(nvjpegDecodeParamsSetOutputFormat(nvjpeg_decode_params,
                                                NVJPEG_OUTPUT_RGB));

  NVJPEG_CALL(nvjpegJpegStreamParse(nv_handle, jpeg.data(), jpeg.size(), 0, 0,
                                    jpeg_stream));

  NVJPEG_CALL(nvjpegDecodeJpegHost(nv_handle, nvjpeg_decoder,
                                   nvjpeg_decoupled_state, nvjpeg_decode_params,
                                   jpeg_stream));

  NVJPEG_CALL(nvjpegDecodeJpegTransferToDevice(
      nv_handle, nvjpeg_decoder, nvjpeg_decoupled_state, jpeg_stream, stream));

  NVJPEG_CALL(nvjpegDecodeJpegDevice(
      nv_handle, nvjpeg_decoder, nvjpeg_decoupled_state, &nv_image, stream));

  CUDA_CALL(cudaStreamSynchronize(stream));

  NVJPEG_CALL(nvjpegDecodeParamsDestroy(nvjpeg_decode_params));
  NVJPEG_CALL(nvjpegJpegStreamDestroy(jpeg_stream));
  NVJPEG_CALL(nvjpegBufferPinnedDestroy(pinned_buffer));
  NVJPEG_CALL(nvjpegBufferDeviceDestroy(device_buffer));
  NVJPEG_CALL(nvjpegJpegStateDestroy(nvjpeg_decoupled_state));
  NVJPEG_CALL(nvjpegDecoderDestroy(nvjpeg_decoder));
  NVJPEG_CALL(nvjpegDestroy(nv_handle));
}

void make_image(nvjpegImage_t &nv_image, uint8_t *&d_img, int size_x,
                int size_y, int num_components, cudaStream_t stream) {
  const size_t num_bytes = num_components * size_y * size_x;

  CUDA_CALL(cudaMallocAsync(&d_img, num_bytes, stream));

  int off = 0;
  for (int c = 0; c < num_components; ++c) {
    nv_image.channel[c] = d_img + off;
    nv_image.pitch[c] = size_x;
    off += size_x * size_y;
  }

  CUDA_CALL(cudaMemsetAsync(d_img, 0, num_bytes, stream));
}

int main() {
  const int size_x = 256;
  const int size_y = 256;
  const int num_components = 3;

  cudaStream_t stream = nullptr;

  nvjpegImage_t nv_image_in;
  uint8_t *d_img_in;
  make_image(nv_image_in, d_img_in, size_x, size_y, num_components, stream);

  std::vector<uint8_t> jpeg;
  encode_image(jpeg, nv_image_in, size_x, size_y, stream);

  CUDA_CALL(cudaFreeAsync(d_img_in, stream));

  nvjpegImage_t nv_image_out;
  uint8_t *d_img_out;
  make_image(nv_image_out, d_img_out, size_x, size_y, num_components, stream);

  decode_jpeg(nv_image_out, jpeg, stream);

  CUDA_CALL(cudaFreeAsync(d_img_out, stream));
}
