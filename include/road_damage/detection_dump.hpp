#pragma once

#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

#include "road_damage/shared_data.hpp"

namespace rd::dump {

/// Appends one JSON object per processed frame:
///
///   {"frame_id":N,"pts_us":N,"detections":[
///      {"class":C,"score":S,"x1":X,"y1":Y,"x2":X,"y2":Y}, ...]}
///
/// The file is consumed by tools/compare_detections, which checks that the
/// synchronous and asynchronous video pipelines produce the same detections
/// for every frame. Float values use 9 significant digits so they round-trip
/// exactly through a float.
class DetectionDumper {
public:
    DetectionDumper() = default;
    ~DetectionDumper() { close(); }

    DetectionDumper(const DetectionDumper&) = delete;
    DetectionDumper& operator=(const DetectionDumper&) = delete;

    /// Opens `path` for writing. Returns false on failure.
    bool open(const std::string& path) {
        close();
        file_ = std::fopen(path.c_str(), "w");
        return file_ != nullptr;
    }

    void close() {
        if (file_ != nullptr) {
            std::fclose(file_);
            file_ = nullptr;
        }
    }

    bool enabled() const { return file_ != nullptr; }

    /// Writes one frame record. No-op when the dumper was not opened.
    bool write(std::uint64_t frame_id, std::int64_t pts_us,
               const std::vector<Detection>& detections) {
        if (file_ == nullptr) {
            return true;
        }

        std::fprintf(file_, "{\"frame_id\":%llu,\"pts_us\":%lld,\"detections\":[",
                     static_cast<unsigned long long>(frame_id),
                     static_cast<long long>(pts_us));
        for (std::size_t i = 0; i < detections.size(); ++i) {
            const Detection& d = detections[i];
            std::fprintf(file_,
                         "%s{\"class\":%d,\"score\":%.9g,\"x1\":%.9g,\"y1\":%.9g,"
                         "\"x2\":%.9g,\"y2\":%.9g}",
                         (i == 0) ? "" : ",", d.classID, static_cast<double>(d.score),
                         static_cast<double>(d.x1), static_cast<double>(d.y1),
                         static_cast<double>(d.x2), static_cast<double>(d.y2));
        }
        std::fputs("]}\n", file_);
        return std::ferror(file_) == 0;
    }

private:
    std::FILE* file_ = nullptr;
};

}  // namespace rd::dump
