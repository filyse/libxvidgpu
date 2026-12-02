#ifndef XVIDGPU_AVI_WRITER_HPP
#define XVIDGPU_AVI_WRITER_HPP

#include <cstdio>
#include <cstdint>
#include <vector>

namespace xvidgpu {

/** Minimal RIFF AVI mux for one MPEG-4 Part 2 video stream (FourCC XVID). */
class AviWriter {
 public:
  /* with_audio: second strl, CBR MP3 192 kbps 48 kHz stereo, chunks "01wb".
   * app is the INFO/ISFT string (MediaInfo "Writing application"), audio files only. */
  bool open(const char *path, unsigned width, unsigned height,
            unsigned fps_num, unsigned fps_den, bool with_audio = false,
            const char *app = nullptr);
  void reserve_frames(unsigned n);
  bool write_sample(const unsigned char *data, unsigned size, int keyframe);
  bool write_audio(const unsigned char *data, unsigned size);
  bool close();
  ~AviWriter() { close(); }

 private:
  struct IndexEnt {
    char id[4];
    std::uint32_t flags;
    std::uint32_t offset;
    std::uint32_t size;
  };

  FILE *fp_ = nullptr;
  unsigned width_ = 0, height_ = 0, fps_num_ = 25, fps_den_ = 1;
  long riff_size_pos_ = 0;
  long hdrl_size_pos_ = 0;
  long strl_size_pos_ = 0;
  long avih_pos_ = 0;
  long strh_pos_ = 0;
  long audio_strh_pos_ = 0;
  long movi_size_pos_ = 0;
  long movi_fourcc_pos_ = 0;
  unsigned nframes_ = 0;
  unsigned n_audio_ = 0;
  unsigned audio_bytes_ = 0;
  unsigned max_chunk_ = 0;
  unsigned nstreams_ = 1;
  std::vector<IndexEnt> index_;

  static void put_u16(FILE *fp, std::uint16_t v);
  static void put_u32(FILE *fp, std::uint32_t v);
  static void put_fourcc(FILE *fp, const char *fcc);
  static void patch_u32(FILE *fp, long pos, std::uint32_t v);
};

bool output_is_avi(const char *path);

}  // namespace xvidgpu

#endif
