#include "llama-file-replace.h"

#include "llama-impl.h"

#include "ggml.h"

#include <cerrno>
#include <cinttypes>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <random>
#include <stdexcept>
#include <system_error>

#ifdef _WIN32
#include <io.h>
#else
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace fs = std::filesystem;

// the paths are UTF-8 on every system, as for ggml_fopen()
static fs::path to_path(const std::string & path) {
    return fs::u8path(path);
}

static std::string to_string(const fs::path & path) {
    return path.u8string();
}

// Creates an empty file that did not exist, for a new version of path_old if that is a file. Returns 0 or an errno.
// The file can hold a private text, so nobody else can open it before it has the permissions of the old version
static int create_new_file(const std::string & path, const std::string & path_old) {
#ifdef _WIN32
    GGML_UNUSED(path_old);

    FILE * fp = ggml_fopen(path.c_str(), "wbx");
    if (fp == nullptr) {
        return errno;
    }
    std::fclose(fp);
#else
    struct stat st_old = {};
    const bool has_old = stat(path_old.c_str(), &st_old) == 0;

    const int fd = open(path.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, has_old ? 0600 : 0666);
    if (fd == -1) {
        return errno;
    }

    if (has_old) {
        mode_t mode = st_old.st_mode & 0777;

        // the permissions of the group are for the group of the old version. If the file cannot get it, its own group gets what
        // everybody has
        if (fchown(fd, (uid_t) -1, st_old.st_gid) != 0) {
            mode = (mode & 0707) | ((mode & 0007) << 3);
        }
        // only root can give a file to somebody else. This process owns the new version then, and could write the old one
        if (fchown(fd, st_old.st_uid, (gid_t) -1) != 0) {
            mode |= 0600;
        }
        if (fchmod(fd, mode) != 0) {
            const int err = errno;
            close(fd);
            unlink(path.c_str());
            return err;
        }
    }
    close(fd);
#endif
    return 0;
}

// Opens a file that exists for writing and leaves its data alone. sync: also waits until the data is on the disk.
// Returns 0 or an errno
static int open_for_writing(const std::string & path, bool sync) {
#ifdef _WIN32
    FILE * fp = ggml_fopen(path.c_str(), "r+b");
    if (fp == nullptr) {
        return errno;
    }
    const int err = sync && _commit(_fileno(fp)) != 0 ? errno : 0;
    std::fclose(fp);
#else
    const int fd = open(path.c_str(), O_WRONLY | O_CLOEXEC);
    if (fd == -1) {
        return errno;
    }
    int err = 0;
    if (sync) {
        do {
            err = fsync(fd) == 0 ? 0 : errno;
        } while (err == EINTR);

        // a file system that cannot do this has nothing to tell
        if (err == EINVAL || err == ENOTSUP || err == ENOSYS) {
            err = 0;
        }
    }
    close(fd);
#endif
    return err;
}

llama_file_replace::llama_file_replace(const std::string & path) : path_dst(path) {
    std::error_code ec;

    // a link that points nowhere names the file that a new version creates
    fs::path dst = to_path(path);
    for (int i = 0; fs::is_symlink(fs::symlink_status(dst, ec)); ++i) {
        const fs::path target = fs::read_symlink(dst, ec);
        if (ec || i == 40) {
            throw std::runtime_error(format("failed to follow the link %s: %s", path.c_str(), ec ? ec.message().c_str() : strerror(ELOOP)));
        }
        dst = dst.parent_path() / target; // target, if it is an absolute path
    }
    path_dst = to_string(dst);

    const fs::file_status st = fs::status(dst, ec);
    if (fs::exists(st)) {
        if (!fs::is_regular_file(st)) {
            return;
        }
        const int err = open_for_writing(path_dst, false);
        if (err != 0) {
            throw std::runtime_error(format("failed to open %s: %s", path_dst.c_str(), strerror(err)));
        }
    }

    std::random_device rd;
    for (int i = 0; ; ++i) {
        // not made of the name of the file, which can have the largest length already
        const uint64_t    id  = ((uint64_t) rd() << 32) | rd();
        const std::string tmp = to_string(dst.parent_path() / format("llama-state-%016" PRIx64 ".tmp", id));

        const int err = create_new_file(tmp, path_dst);
        if (err == 0) {
            path_tmp = tmp;
            return;
        }
        if (err != EEXIST || i == 10) {
            throw std::runtime_error(format("failed to create a new version of %s: %s", path_dst.c_str(), strerror(err)));
        }
    }
}

llama_file_replace::~llama_file_replace() {
    if (!path_tmp.empty()) {
        std::error_code ec;
        fs::remove(to_path(path_tmp), ec);
    }
}

const std::string & llama_file_replace::path() const {
    return path_tmp.empty() ? path_dst : path_tmp;
}

void llama_file_replace::commit(size_t n_bytes) {
    if (path_tmp.empty()) {
        return;
    }

    std::error_code ec;

    const uintmax_t size = fs::file_size(to_path(path_tmp), ec);
    if (ec || size != n_bytes) {
        throw std::runtime_error(format("the new version of %s has %" PRIu64 " of %" PRIu64 " bytes",
                    path_dst.c_str(), ec ? (uint64_t) 0 : (uint64_t) size, (uint64_t) n_bytes));
    }

    // without this the name can be on the disk before the data, and a power failure would leave neither version
    const int err = open_for_writing(path_tmp, true);
    if (err != 0) {
        throw std::runtime_error(format("failed to write the new version of %s to the disk: %s", path_dst.c_str(), strerror(err)));
    }

    fs::rename(to_path(path_tmp), to_path(path_dst), ec);
    if (ec) {
        throw std::runtime_error(format("failed to replace %s: %s", path_dst.c_str(), ec.message().c_str()));
    }
    path_tmp.clear();
}
