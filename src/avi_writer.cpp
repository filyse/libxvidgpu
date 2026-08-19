#include "avi_writer.hpp"
#include <cstring>
#include <cctype>

namespace xvidgpu {

void AviWriter::put_u16(FILE *fp, std::uint16_t v) {
  unsigned char b[2] = { (unsigned char)(v & 0xFF), (unsigned char)(v >> 8) };
  std::fwrite(b, 1, 2, fp);
}

void AviWriter::put_u32(FILE *fp, std::uint32_t v) {
  unsigned char b[4] = {
    (unsigned char)(v & 0xFF),
    (unsigned char)((v >> 8) & 0xFF),
    (unsigned char)((v >> 16) & 0xFF),
    (unsigned char)((v >> 24) & 0xFF)
  };
  std::fwrite(b, 1, 4, fp);
}

void AviWriter::put_fourcc(FILE *fp, const char *fcc) {
  std::fwrite(fcc, 1, 4, fp);
}

void AviWriter::patch_u32(FILE *fp, long pos, std::uint32_t v) {
  const long cur = std::ftell(fp);
  std::fseek(fp, pos, SEEK_SET);
  put_u32(fp, v);
  std::fseek(fp, cur, SEEK_SET);
}

bool output_is_avi(const char *path) {
  if (!path) return true;
  const char *dot = std::strrchr(path, '.');
  if (!dot) return true;
  char ext[8] = {};
  std::size_t n = 0;
  for (const char *p = dot + 1; *p && n < 7; p++, n++)
    ext[n] = (char)std::tolower((unsigned char)*p);
  if (std::strcmp(ext, "m4v") == 0 || std::strcmp(ext, "m4s") == 0 ||
      std::strcmp(ext, "mpeg") == 0 || std::strcmp(ext, "mpg") == 0)
    return false;
  return true;
}

bool AviWriter::open(const char *path, unsigned width, unsigned height,
                     unsigned fps_num, unsigned fps_den) {
  close();
  fp_ = std::fopen(path, "wb");
  if (!fp_) return false;
  width_ = width;
  height_ = height;
  fps_num_ = fps_num ? fps_num : 25;
  fps_den_ = fps_den ? fps_den : 1;
  nframes_ = 0;
  max_chunk_ = 0;
  index_.clear();

  put_fourcc(fp_, "RIFF");
  riff_size_pos_ = std::ftell(fp_);
  put_u32(fp_, 0);
  put_fourcc(fp_, "AVI ");

  put_fourcc(fp_, "LIST");
  hdrl_size_pos_ = std::ftell(fp_);
  put_u32(fp_, 0);
  put_fourcc(fp_, "hdrl");

  put_fourcc(fp_, "avih");
  put_u32(fp_, 56);
  avih_pos_ = std::ftell(fp_);
  for (int i = 0; i < 14; i++)
    put_u32(fp_, 0);

  put_fourcc(fp_, "LIST");
  strl_size_pos_ = std::ftell(fp_);
  put_u32(fp_, 0);
  put_fourcc(fp_, "strl");

  put_fourcc(fp_, "strh");
  put_u32(fp_, 56);
  strh_pos_ = std::ftell(fp_);
  for (int i = 0; i < 14; i++)
    put_u32(fp_, 0);

  put_fourcc(fp_, "strf");
  put_u32(fp_, 40);
  put_u32(fp_, 40);
  put_u32(fp_, width_);
  put_u32(fp_, height_);
  put_u16(fp_, 1);
  put_u16(fp_, 24);
  put_fourcc(fp_, "XVID");
  put_u32(fp_, width_ * height_ * 3u);
  put_u32(fp_, 0);
  put_u32(fp_, 0);
  put_u32(fp_, 0);
  put_u32(fp_, 0);

  const long after_strl = std::ftell(fp_);
  patch_u32(fp_, strl_size_pos_, (std::uint32_t)(after_strl - strl_size_pos_ - 4));
  patch_u32(fp_, hdrl_size_pos_, (std::uint32_t)(after_strl - hdrl_size_pos_ - 4));

  put_fourcc(fp_, "LIST");
  movi_size_pos_ = std::ftell(fp_);
  put_u32(fp_, 0);
  put_fourcc(fp_, "movi");
  movi_fourcc_pos_ = std::ftell(fp_) - 4;
  return true;
}

void AviWriter::reserve_frames(unsigned n) {
  if (n)
    index_.reserve(n);
}

bool AviWriter::write_sample(const unsigned char *data, unsigned size, int keyframe) {
  if (!fp_ || !data || size == 0) return false;
  const long chunk_pos = std::ftell(fp_);
  put_fourcc(fp_, "00dc");
  put_u32(fp_, size);
  if (std::fwrite(data, 1, size, fp_) != size)
    return false;
  if (size & 1)
    std::fputc(0, fp_);
  IndexEnt e;
  e.flags = keyframe ? 0x10u : 0u; /* AVIIF_KEYFRAME */
  e.offset = (std::uint32_t)(chunk_pos - movi_fourcc_pos_);
  e.size = size;
  index_.push_back(e);
  if (size > max_chunk_) max_chunk_ = size;
  nframes_++;
  return true;
}

bool AviWriter::close() {
  if (!fp_) return true;

  const long after_movi = std::ftell(fp_);
  patch_u32(fp_, movi_size_pos_, (std::uint32_t)(after_movi - movi_size_pos_ - 4));

  put_fourcc(fp_, "idx1");
  put_u32(fp_, (std::uint32_t)(index_.size() * 16u));
  for (const IndexEnt &e : index_) {
    put_fourcc(fp_, "00dc");
    put_u32(fp_, e.flags);
    put_u32(fp_, e.offset);
    put_u32(fp_, e.size);
  }

  const std::uint32_t us_per_frame =
      (std::uint32_t)((1000000ull * fps_den_) / (fps_num_ ? fps_num_ : 25));
  std::fseek(fp_, avih_pos_, SEEK_SET);
  put_u32(fp_, us_per_frame);
  put_u32(fp_, max_chunk_ ? (max_chunk_ * fps_num_ / fps_den_) : 0);
  put_u32(fp_, 0);
  put_u32(fp_, 0x10 | 0x20); /* HASINDEX | ISINTERLEAVED */
  put_u32(fp_, nframes_);
  put_u32(fp_, 0);
  put_u32(fp_, 1);
  put_u32(fp_, max_chunk_);
  put_u32(fp_, width_);
  put_u32(fp_, height_);
  put_u32(fp_, 0);
  put_u32(fp_, 0);
  put_u32(fp_, 0);
  put_u32(fp_, 0);

  std::fseek(fp_, strh_pos_, SEEK_SET);
  put_fourcc(fp_, "vids");
  put_fourcc(fp_, "XVID");
  put_u32(fp_, 0);
  put_u16(fp_, 0);
  put_u16(fp_, 0);
  put_u32(fp_, 0);
  put_u32(fp_, fps_den_);
  put_u32(fp_, fps_num_);
  put_u32(fp_, 0);
  put_u32(fp_, nframes_);
  put_u32(fp_, max_chunk_);
  put_u32(fp_, 0xFFFFFFFFu);
  put_u32(fp_, 0);
  put_u16(fp_, 0);
  put_u16(fp_, 0);
  put_u16(fp_, (std::uint16_t)width_);
  put_u16(fp_, (std::uint16_t)height_);

  const long end = std::fseek(fp_, 0, SEEK_END) == 0 ? std::ftell(fp_) : 0;
  if (end >= 8)
    patch_u32(fp_, riff_size_pos_, (std::uint32_t)(end - 8));

  std::fclose(fp_);
  fp_ = nullptr;
  return nframes_ > 0;
}

}  // namespace xvidgpu
