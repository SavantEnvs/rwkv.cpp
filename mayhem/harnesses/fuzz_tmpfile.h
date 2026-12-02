// Shared helper: the rwkv.cpp API only takes paths, so each input is written to a
// private temp file under $TMPDIR (fallback /tmp).
#pragma once
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <string>

static inline std::string fuzz_tmp_template(const char * tag) {
    const char * dir = getenv("TMPDIR");
    if (!dir || !*dir) dir = "/tmp";
    return std::string(dir) + "/rwkv_fuzz_" + tag + "_XXXXXX";
}

// Writes data to a new temp file; returns its path, or "" on failure.
static inline std::string fuzz_write_tmp(const char * tag, const uint8_t * data, size_t size) {
    std::string path = fuzz_tmp_template(tag);
    int fd = mkstemp(&path[0]);
    if (fd < 0) return "";
    size_t off = 0;
    while (off < size) {
        ssize_t w = write(fd, data + off, size - off);
        if (w <= 0) { close(fd); unlink(path.c_str()); return ""; }
        off += (size_t) w;
    }
    close(fd);
    return path;
}
