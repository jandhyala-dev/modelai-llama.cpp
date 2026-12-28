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
#include <vector>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <fcntl.h>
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

static std::error_code last_error() {
#ifdef _WIN32
    return { (int) GetLastError(), std::system_category() };
#else
    return { errno, std::generic_category() };
#endif
}

// Windows: a program can open a file so that others cannot open, replace or remove it, for example to back it up or to look for
// viruses. That is over soon in most cases, so f() is called again for up to two seconds.
// had_access: this process may do it, so "access denied" can only mean that the file is open
template <typename F>
static std::error_code try_again(bool had_access, const F & f) {
    std::error_code err = f();
#ifdef _WIN32
    for (int i = 0; i < 100; ++i) {
        const DWORD code = (DWORD) err.value();
        if (code != ERROR_SHARING_VIOLATION && code != ERROR_LOCK_VIOLATION && !(had_access && code == ERROR_ACCESS_DENIED)) {
            break;
        }
        Sleep(20);
        err = f();
    }
#else
    GGML_UNUSED(had_access);
#endif
    return err;
}

#ifdef _WIN32
// a handle that lets other programs do everything with the file at the same time
static HANDLE open_shared(const fs::path & path, DWORD access) {
    return CreateFileW(path.c_str(), access, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
}

// gives an open file the access list of another one
static bool copy_access_list(const fs::path & src, HANDLE dst) {
    DWORD flags = 0;
    if (!GetVolumeInformationByHandleW(dst, nullptr, 0, nullptr, nullptr, &flags, nullptr, 0) || (flags & FILE_PERSISTENT_ACLS) == 0) {
        return true; // a file system without access lists
    }
    DWORD size = 0;
    GetFileSecurityW(src.c_str(), DACL_SECURITY_INFORMATION, nullptr, 0, &size);
    std::vector<uint64_t> data(size/sizeof(uint64_t) + 1); // aligned
    if (!GetFileSecurityW(src.c_str(), DACL_SECURITY_INFORMATION, data.data(), size, &size)) {
        return false;
    }
    // the entries that come from the directory stay marked as such, this is how the system wants to be told
    SECURITY_DESCRIPTOR_CONTROL control = 0;
    DWORD revision = 0;
    if (GetSecurityDescriptorControl(data.data(), &control, &revision) && (control & SE_DACL_AUTO_INHERITED) != 0) {
        SetSecurityDescriptorControl(data.data(), SE_DACL_AUTO_INHERIT_REQ, SE_DACL_AUTO_INHERIT_REQ);
    }
    return SetKernelObjectSecurity(dst, DACL_SECURITY_INFORMATION, data.data());
}
#endif

// Creates an empty file that did not exist, for a new version of path_old if that is a file.
// The file can hold a private text, so nobody else can open it before it has the permissions of the old version
static std::error_code create_new_file(const std::string & path, const std::string & path_old) {
#ifdef _WIN32
    const HANDLE file = CreateFileW(to_path(path).c_str(), GENERIC_WRITE | WRITE_DAC, 0, nullptr, CREATE_NEW, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (file == INVALID_HANDLE_VALUE) {
        return last_error();
    }
    std::error_code ec;
    std::error_code err;
    if (fs::exists(to_path(path_old), ec) && !copy_access_list(to_path(path_old), file)) {
        err = last_error();
    }
    CloseHandle(file);
    if (err) {
        fs::remove(to_path(path), ec);
        return err;
    }
#else
    struct stat st_old = {};
    const bool has_old = stat(path_old.c_str(), &st_old) == 0;

    const int fd = open(path.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, has_old ? 0600 : 0666);
    if (fd == -1) {
        return last_error();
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
            const std::error_code err = last_error();
            close(fd);
            unlink(path.c_str());
            return err;
        }
    }
    close(fd);
#endif
    return {};
}

// Opens a file that exists for writing (Windows: and for removing) and leaves its data alone. sync: also waits until the data is on
// the disk
static std::error_code open_for_writing(const std::string & path, bool sync) {
    std::error_code err;
#ifdef _WIN32
    const HANDLE file = open_shared(to_path(path), GENERIC_WRITE | DELETE);
    if (file == INVALID_HANDLE_VALUE) {
        return last_error();
    }
    if (sync && !FlushFileBuffers(file)) {
        err = last_error();
    }
    CloseHandle(file);
#else
    const int fd = open(path.c_str(), O_WRONLY | O_CLOEXEC);
    if (fd == -1) {
        return last_error();
    }
    if (sync) {
        int ret = 0;
        do {
            ret = fsync(fd);
        } while (ret != 0 && errno == EINTR);

        // a file system that cannot do this has nothing to tell
        if (ret != 0 && errno != EINVAL && errno != ENOTSUP && errno != ENOSYS) {
            err = last_error();
        }
    }
    close(fd);
#endif
    return err;
}

// gives the new version the name of the old one, in one step
static std::error_code replace_file(const std::string & path_new, const std::string & path_old) {
    std::error_code err;
#ifdef _WIN32
    // Windows 10 can do on NTFS what rename() does everywhere else: the name belongs to the new version at once, and a program that
    // has the old one open keeps it. The headers have this only for programs that do not run on an older Windows
    struct rename_info {
        DWORD   flags;
        HANDLE  directory;
        DWORD   name_size;
        wchar_t name[1];
    };
    constexpr auto  rename_info_class = (FILE_INFO_BY_HANDLE_CLASS) 22; // FileRenameInfoEx
    constexpr DWORD rename_flags      = 0x1 | 0x2;                     // FILE_RENAME_FLAG_REPLACE_IF_EXISTS | FILE_RENAME_FLAG_POSIX_SEMANTICS

    const std::wstring name = fs::absolute(to_path(path_old), err).wstring();
    if (err) {
        return err;
    }
    const size_t size = sizeof(rename_info) + name.size()*sizeof(wchar_t);
    std::vector<uint64_t> data(size/sizeof(uint64_t) + 1); // aligned
    auto * info = reinterpret_cast<rename_info *>(data.data());
    info->flags     = rename_flags;
    info->name_size = (DWORD) (name.size()*sizeof(wchar_t));
    std::memcpy(info->name, name.data(), info->name_size);

    const HANDLE file = open_shared(to_path(path_new), DELETE | SYNCHRONIZE);
    if (file == INVALID_HANDLE_VALUE) {
        return last_error();
    }
    if (!SetFileInformationByHandle(file, rename_info_class, info, (DWORD) size)) {
        err = last_error();
    }
    CloseHandle(file);

    // an older Windows, or a file system that does not know it
    if (err && err.value() != ERROR_SHARING_VIOLATION && err.value() != ERROR_ACCESS_DENIED) {
        err = MoveFileExW(to_path(path_new).c_str(), name.c_str(), MOVEFILE_REPLACE_EXISTING) ? std::error_code() : last_error();
    }
#else
    fs::rename(to_path(path_new), to_path(path_old), err);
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
        const std::error_code err = try_again(false, [&]() { return open_for_writing(path_dst, false); });
        if (err) {
            throw std::runtime_error(format("failed to open %s: %s", path_dst.c_str(), err.message().c_str()));
        }
    }

    std::random_device rd;
    for (int i = 0; ; ++i) {
        // not made of the name of the file, which can have the largest length already
        const uint64_t    id  = ((uint64_t) rd() << 32) | rd();
        const std::string tmp = to_string(dst.parent_path() / format("llama-state-%016" PRIx64 ".tmp", id));

        const std::error_code err = create_new_file(tmp, path_dst);
        if (!err) {
            path_tmp = tmp;
            return;
        }
        if (err != std::errc::file_exists || i == 10) {
            throw std::runtime_error(format("failed to create a new version of %s: %s", path_dst.c_str(), err.message().c_str()));
        }
    }
}

llama_file_replace::~llama_file_replace() {
    if (!path_tmp.empty()) {
        try_again(true, [&]() {
            std::error_code ec;
            fs::remove(to_path(path_tmp), ec);
            return ec;
        });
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
    std::error_code err = try_again(false, [&]() { return open_for_writing(path_tmp, true); });
    if (err) {
        throw std::runtime_error(format("failed to write the new version of %s to the disk: %s", path_dst.c_str(), err.message().c_str()));
    }

    err = try_again(true, [&]() { return replace_file(path_tmp, path_dst); });
    if (err) {
        throw std::runtime_error(format("failed to replace %s: %s", path_dst.c_str(), err.message().c_str()));
    }
    path_tmp.clear();
}

std::unique_ptr<FILE, llama_file_closer> llama_file_open_shared(const std::string & path) {
    FILE * file = nullptr;
    const std::error_code err = try_again(false, [&]() -> std::error_code {
#ifdef _WIN32
        const HANDLE handle = open_shared(to_path(path), GENERIC_READ);
        if (handle == INVALID_HANDLE_VALUE) {
            return last_error();
        }
        const int fd = _open_osfhandle((intptr_t) handle, _O_RDONLY | _O_BINARY);
        if (fd == -1) {
            CloseHandle(handle);
            return { errno, std::generic_category() };
        }
        file = _fdopen(fd, "rb");
        if (file == nullptr) {
            const int res = errno;
            _close(fd);
            return { res, std::generic_category() };
        }
#else
        file = std::fopen(path.c_str(), "rb");
        if (file == nullptr) {
            return last_error();
        }
#endif
        return {};
    });
    if (err) {
        throw std::runtime_error(format("failed to open %s: %s", path.c_str(), err.message().c_str()));
    }
    return std::unique_ptr<FILE, llama_file_closer>(file);
}
