// [claude 12-25] --schedule NAME[,key=value..]: who goes first and who gets the time when several requests are there (--batch).
// The order of the queue is applied by the server (serve/schedule.py; the engine tells it which, INFO schedule_order=), the reading of long
// prompts and the time of the running replies by the engine.  A new plan is one row of kSchedules.
#pragma once

#include <cstdlib>
#include <string>

namespace strata::program {

struct Schedule {
    std::string name = "fifo";
    std::string order = "fifo";   ///< serve/schedule.py: fifo, radiance, strata, random; with ":number" its setting
    double slice_ms = 0.0;        ///< the longest a running reply stands still for a read (0: a read stops only between its chunks)
    double weight = 0.5;          ///< the replies' time in a stop: weight x (replies with much less to read / requests to be read) x the slice
    double share = -1.0;          ///< ... or this share of the slice whatever waits (-1: by weight)
};

struct ScheduleRow { const char* name; const char* order; double slice_ms, weight; const char* what; };
inline constexpr ScheduleRow kSchedules[] = {
    {"fifo", "fifo", 0.0, 0.5, "arrival order, a read stops only between its chunks: the most tokens in all, replies may stand still for seconds"},
    {"throughput", "strata", 60.0, 0.0, "short requests first, running replies get just enough to go on"},
    {"balanced", "strata", 60.0, 0.5, "short requests first, running chats get their share beside a long read"},
    {"chat", "strata", 60.0, 1.0, "as balanced, twice the share: chats finish soonest, long prompts wait longest"},
    {"radiance", "radiance", 60.0, 0.5, "the order of Radiance's scheduler: priority, then the shortest, 120 s at most"},
};

/// "" on success, else what is wrong with `text` and what there is.
inline std::string parse_schedule(const std::string& text, Schedule& out) {
    std::string names;
    for (const ScheduleRow& r : kSchedules) names += (names.empty() ? "" : ", ") + std::string(r.name);
    size_t at = text.find(',');
    const std::string name = text.substr(0, at);
    const ScheduleRow* row = nullptr;
    for (const ScheduleRow& r : kSchedules) if (name == r.name) row = &r;
    if (row == nullptr) return "--schedule " + name + ": one of " + names;
    Schedule s;
    s.name = row->name; s.order = row->order; s.slice_ms = row->slice_ms; s.weight = row->weight;
    while (at != std::string::npos) {
        const size_t from = at + 1;
        at = text.find(',', from);
        const std::string item = text.substr(from, at == std::string::npos ? at : at - from);
        const size_t eq = item.find('=');
        const std::string key = item.substr(0, eq), value = eq == std::string::npos ? "" : item.substr(eq + 1);
        if (key == "order") {
            const std::string kind = value.substr(0, value.find(':'));
            if (kind != "fifo" && kind != "radiance" && kind != "strata" && kind != "random") return "--schedule order=" + value + ": one of fifo, radiance, strata, random";
            if (value.find_first_not_of("abcdefghijklmnopqrstuvwxyz0123456789.:") != std::string::npos) return "--schedule order=" + value + ": a name, or name:number";
            if (const size_t c = value.find(':'); c != std::string::npos && (c + 1 == value.size() || value.find_first_not_of("0123456789.", c + 1) != std::string::npos ||
                value.find_first_of("0123456789", c + 1) == std::string::npos || value.find('.', c + 1) != value.rfind('.') || value.size() - c > 16))
                return "--schedule order=" + value + ": a number after the colon";
            s.order = value;
            continue;
        }
        char* end = nullptr;
        const double v = std::strtod(value.c_str(), &end);
        if (value.empty() || *end != '\0' || !(v >= 0.0)) return "--schedule " + item + ": key=number";
        if (key == "slice" && (v == 0.0 || (v >= 5.0 && v <= 10000.0))) s.slice_ms = v;
        else if (key == "weight" && v <= 4.0) s.weight = v;
        else if (key == "share" && v <= 2.0) s.share = v;
        else return "--schedule " + item + ": slice=0 or 5..10000 (ms), weight=0..4, share=0..2, order=NAME";
    }
    out = s;
    return "";
}

}  // namespace strata::program
