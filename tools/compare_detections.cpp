// Compares two per-frame JSONL detection dumps produced by
// road_damage_video / road_damage_async (--dump-detections).
//
// Matching: for each frame, every detection on the left is paired with the
// unused detection on the right that has the same class and the highest IoU.
// A pair counts as matched when IoU >= --iou. Class, score and box deltas are
// then checked against the tolerances.
//
// exit codes: 0 = pass, 1 = mismatch, 2 = usage / I/O error.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace {

const char* kClassNames[] = {"D00", "D10", "D20", "D40"};

struct Box {
    double x1 = 0.0;
    double y1 = 0.0;
    double x2 = 0.0;
    double y2 = 0.0;
};

struct Det {
    int cls = -1;
    double score = 0.0;
    Box box;
};

struct FrameRecord {
    std::uint64_t frame_id = 0;
    std::int64_t pts_us = 0;
    std::vector<Det> detections;
};

struct Options {
    std::string left;
    std::string right;
    double iou = 0.99;
    double score_atol = 1e-3;
    double box_atol = 1.0;
    int max_unmatched = 0;
    int max_report = 20;
};

void usage(const char* argv0) {
    std::printf(
        "usage: %s --left PATH --right PATH [--iou 0.99]\n"
        "       [--score-atol 1e-3] [--box-atol 1.0] [--max-unmatched 0]\n"
        "       [--max-report 20]\n"
        "\n"
        "  --left PATH          sync/async JSONL dump (reference)\n"
        "  --right PATH         sync/async JSONL dump (candidate)\n"
        "  --iou F              minimum IoU for a detection pair (default 0.99)\n"
        "  --score-atol F       max |score delta| on matched pairs (default 1e-3)\n"
        "  --box-atol F         max |box coordinate delta| in px (default 1.0)\n"
        "  --max-unmatched N    allowed unmatched detections (default 0)\n"
        "  --max-report N       max mismatch lines printed (default 20)\n",
        argv0);
}

bool parse_args(int argc, char** argv, Options& opt) {
    auto need_value = [&](int& i) -> std::string {
        if (i + 1 >= argc) {
            std::fprintf(stderr, "missing value for %s\n", argv[i]);
            std::exit(2);
        }
        return argv[++i];
    };

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--left") {
            opt.left = need_value(i);
        } else if (arg == "--right") {
            opt.right = need_value(i);
        } else if (arg == "--iou") {
            opt.iou = std::atof(need_value(i).c_str());
        } else if (arg == "--score-atol") {
            opt.score_atol = std::atof(need_value(i).c_str());
        } else if (arg == "--box-atol") {
            opt.box_atol = std::atof(need_value(i).c_str());
        } else if (arg == "--max-unmatched") {
            opt.max_unmatched = std::atoi(need_value(i).c_str());
        } else if (arg == "--max-report") {
            opt.max_report = std::atoi(need_value(i).c_str());
        } else if (arg == "--help" || arg == "-h") {
            usage(argv[0]);
            std::exit(0);
        } else {
            std::fprintf(stderr, "unknown argument: %s\n", arg.c_str());
            usage(argv[0]);
            return false;
        }
    }

    if (opt.left.empty() || opt.right.empty()) {
        std::fprintf(stderr, "--left and --right are required\n");
        usage(argv[0]);
        return false;
    }
    if (opt.iou <= 0.0 || opt.iou > 1.0) {
        std::fprintf(stderr, "--iou must be in (0, 1]\n");
        return false;
    }
    if (opt.max_unmatched < 0 || opt.max_report < 0) {
        std::fprintf(stderr, "--max-unmatched and --max-report must be non-negative\n");
        return false;
    }
    return true;
}

bool parse_line(const std::string& line, FrameRecord& out, std::string& err) {
    unsigned long long frame_id = 0;
    long long pts_us = 0;
    int consumed = 0;
    if (std::sscanf(line.c_str(),
                    "{\"frame_id\":%llu,\"pts_us\":%lld,\"detections\":[%n", &frame_id,
                    &pts_us, &consumed) != 2 ||
        consumed <= 0) {
        err = "malformed frame header";
        return false;
    }

    out.frame_id = static_cast<std::uint64_t>(frame_id);
    out.pts_us = static_cast<std::int64_t>(pts_us);
    out.detections.clear();

    const char* p = line.c_str() + consumed;
    while (*p != ']') {
        if (*p == '\0') {
            err = "unterminated detections array";
            return false;
        }

        int cls = -1;
        double score = 0.0;
        double x1 = 0.0;
        double y1 = 0.0;
        double x2 = 0.0;
        double y2 = 0.0;
        int n = 0;
        if (std::sscanf(p,
                        "{\"class\":%d,\"score\":%lf,\"x1\":%lf,\"y1\":%lf,\"x2\":%lf,"
                        "\"y2\":%lf}%n",
                        &cls, &score, &x1, &y1, &x2, &y2, &n) != 6 ||
            n <= 0) {
            err = "malformed detection object";
            return false;
        }

        Det det;
        det.cls = cls;
        det.score = score;
        det.box = Box{x1, y1, x2, y2};
        out.detections.push_back(det);

        p += n;
        if (*p == ',') {
            ++p;
        } else if (*p != ']') {
            err = "expected ',' or ']' after detection";
            return false;
        }
    }
    return true;
}

bool read_jsonl(const std::string& path, std::vector<FrameRecord>& frames,
                std::string& err) {
    std::ifstream in(path);
    if (!in.is_open()) {
        err = "cannot open " + path;
        return false;
    }

    std::string line;
    std::size_t line_no = 0;
    while (std::getline(in, line)) {
        ++line_no;
        if (line.empty()) {
            continue;
        }
        FrameRecord rec;
        std::string why;
        if (!parse_line(line, rec, why)) {
            err = path + ":" + std::to_string(line_no) + ": " + why;
            return false;
        }
        frames.push_back(std::move(rec));
    }
    if (in.bad()) {
        err = "read error on " + path;
        return false;
    }
    return true;
}

double iou(const Box& a, const Box& b) {
    const double ix1 = std::max(a.x1, b.x1);
    const double iy1 = std::max(a.y1, b.y1);
    const double ix2 = std::min(a.x2, b.x2);
    const double iy2 = std::min(a.y2, b.y2);
    const double iw = ix2 - ix1;
    const double ih = iy2 - iy1;
    if (iw <= 0.0 || ih <= 0.0) {
        return 0.0;
    }
    const double inter = iw * ih;
    const double area_a = (a.x2 - a.x1) * (a.y2 - a.y1);
    const double area_b = (b.x2 - b.x1) * (b.y2 - b.y1);
    const double uni = area_a + area_b - inter;
    return (uni > 0.0) ? (inter / uni) : 0.0;
}

const char* class_name(int cls) {
    if (cls >= 0 && cls < 4) {
        return kClassNames[cls];
    }
    return "?";
}

std::string frame_title(const FrameRecord& frame) {
    return "frame " + std::to_string(frame.frame_id) + " (pts " +
           std::to_string(frame.pts_us) + " us)";
}

}  // namespace

int main(int argc, char** argv) {
    Options opt;
    if (!parse_args(argc, argv, opt)) {
        return 2;
    }

    std::vector<FrameRecord> left;
    std::vector<FrameRecord> right;
    std::string err;
    if (!read_jsonl(opt.left, left, err) || !read_jsonl(opt.right, right, err)) {
        std::fprintf(stderr, "error: %s\n", err.c_str());
        return 2;
    }

    std::unordered_map<std::uint64_t, std::size_t> left_index;
    std::unordered_map<std::uint64_t, std::size_t> right_index;
    for (std::size_t i = 0; i < left.size(); ++i) {
        if (!left_index.emplace(left[i].frame_id, i).second) {
            std::fprintf(stderr, "error: duplicate frame_id %llu in %s\n",
                         static_cast<unsigned long long>(left[i].frame_id),
                         opt.left.c_str());
            return 2;
        }
    }
    for (std::size_t i = 0; i < right.size(); ++i) {
        if (!right_index.emplace(right[i].frame_id, i).second) {
            std::fprintf(stderr, "error: duplicate frame_id %llu in %s\n",
                         static_cast<unsigned long long>(right[i].frame_id),
                         opt.right.c_str());
            return 2;
        }
    }

    std::size_t left_detections = 0;
    std::size_t right_detections = 0;
    for (const FrameRecord& f : left) {
        left_detections += f.detections.size();
    }
    for (const FrameRecord& f : right) {
        right_detections += f.detections.size();
    }

    int failures = 0;
    auto report = [&](const std::string& message) {
        if (failures < opt.max_report) {
            std::printf("%s\n", message.c_str());
        }
        ++failures;
    };

    std::size_t matched_frames = 0;
    std::size_t timestamp_mismatches = 0;
    std::size_t matched_detections = 0;
    std::size_t unmatched_left = 0;
    std::size_t unmatched_right = 0;
    double max_score_delta = 0.0;
    double max_box_delta = 0.0;
    std::string max_score_where;
    std::string max_box_where;

    std::vector<bool> right_frame_used(right.size(), false);

    for (const FrameRecord& lf : left) {
        const auto it = right_index.find(lf.frame_id);
        if (it == right_index.end()) {
            report(frame_title(lf) + ": missing on the right side");
            continue;
        }

        const FrameRecord& rf = right[it->second];
        right_frame_used[it->second] = true;
        ++matched_frames;

        if (lf.pts_us != rf.pts_us) {
            ++timestamp_mismatches;
            report(frame_title(lf) + ": pts_us differs on the right side (" +
                   std::to_string(rf.pts_us) + " us)");
        }

        std::vector<bool> used(rf.detections.size(), false);
        for (const Det& ld : lf.detections) {
            std::size_t best = rf.detections.size();
            double best_iou = 0.0;
            for (std::size_t j = 0; j < rf.detections.size(); ++j) {
                if (used[j] || rf.detections[j].cls != ld.cls) {
                    continue;
                }
                const double value = iou(ld.box, rf.detections[j].box);
                if (value > best_iou) {
                    best_iou = value;
                    best = j;
                }
            }

            if (best == rf.detections.size() || best_iou < opt.iou) {
                ++unmatched_left;
                char buffer[256];
                std::snprintf(buffer, sizeof(buffer),
                              "  %s %s score=%.6f box=[%.2f, %.2f, %.2f, %.2f]",
                              frame_title(lf).c_str(), class_name(ld.cls), ld.score,
                              ld.box.x1, ld.box.y1, ld.box.x2, ld.box.y2);
                report(buffer);
                continue;
            }

            used[best] = true;
            ++matched_detections;

            const Det& rd = rf.detections[best];
            const double score_delta = std::fabs(ld.score - rd.score);
            const double box_delta =
                std::max({std::fabs(ld.box.x1 - rd.box.x1),
                          std::fabs(ld.box.y1 - rd.box.y1),
                          std::fabs(ld.box.x2 - rd.box.x2),
                          std::fabs(ld.box.y2 - rd.box.y2)});
            if (score_delta > max_score_delta) {
                max_score_delta = score_delta;
                max_score_where = frame_title(lf);
            }
            if (box_delta > max_box_delta) {
                max_box_delta = box_delta;
                max_box_where = frame_title(lf);
            }
        }

        for (std::size_t j = 0; j < rf.detections.size(); ++j) {
            if (used[j]) {
                continue;
            }
            ++unmatched_right;
            char buffer[256];
            std::snprintf(buffer, sizeof(buffer),
                          "  %s unmatched right %s score=%.6f box=[%.2f, %.2f, %.2f, %.2f]",
                          frame_title(lf).c_str(), class_name(rf.detections[j].cls),
                          rf.detections[j].score, rf.detections[j].box.x1,
                          rf.detections[j].box.y1, rf.detections[j].box.x2,
                          rf.detections[j].box.y2);
            report(buffer);
        }
    }

    for (std::size_t i = 0; i < right.size(); ++i) {
        if (!right_frame_used[i]) {
            report(frame_title(right[i]) + ": missing on the left side");
        }
    }

    const std::size_t left_unmatched_frames = left.size() - matched_frames;
    const std::size_t right_unmatched_frames = right.size() - matched_frames;
    const std::size_t frame_mismatches =
        left_unmatched_frames + right_unmatched_frames;

    std::printf("\n");
    std::printf("left        : %s (%zu frames, %zu detections)\n", opt.left.c_str(),
                left.size(), left_detections);
    std::printf("right       : %s (%zu frames, %zu detections)\n", opt.right.c_str(),
                right.size(), right_detections);
    std::printf("frames      : matched=%zu, mismatched=%zu, pts_mismatched=%zu\n",
                matched_frames, frame_mismatches, timestamp_mismatches);
    std::printf("detections  : matched=%zu, left_only=%zu, right_only=%zu\n",
                matched_detections, unmatched_left, unmatched_right);
    std::printf("max score   : %.6g%s%s\n", max_score_delta,
                max_score_where.empty() ? "" : " at ", max_score_where.c_str());
    std::printf("max box     : %.6g px%s%s\n", max_box_delta,
                max_box_where.empty() ? "" : " at ", max_box_where.c_str());

    const bool frames_ok = (frame_mismatches == 0) && (timestamp_mismatches == 0);
    const bool unmatched_ok =
        (unmatched_left + unmatched_right) <=
        static_cast<std::size_t>(opt.max_unmatched);
    const bool score_ok = (max_score_delta <= opt.score_atol);
    const bool box_ok = (max_box_delta <= opt.box_atol);

    if (frames_ok && unmatched_ok && score_ok && box_ok) {
        std::printf("result      : PASS\n");
        return 0;
    }

    std::printf("result      : FAIL");
    if (!frames_ok) {
        std::printf(" (frame/timestamp sets differ)");
    }
    if (!unmatched_ok) {
        std::printf(" (unmatched detections %zu > %d)",
                    unmatched_left + unmatched_right, opt.max_unmatched);
    }
    if (!score_ok) {
        std::printf(" (score delta %.6g > %.6g)", max_score_delta, opt.score_atol);
    }
    if (!box_ok) {
        std::printf(" (box delta %.6g px > %.6g px)", max_box_delta, opt.box_atol);
    }
    std::printf("\n");
    return 1;
}
