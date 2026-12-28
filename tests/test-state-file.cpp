// A state file is replaced when its new version is complete. A save that fails at any point says so and leaves the file as it was,
// to the byte: llama_state_save_file(), llama_state_seq_save_file(), and llama_file_replace, which both and the server use.
//
//   1. the disk is full: after 0 bytes, 1, 4096, half of them, and all but the last one (a limit on the size of files stands in
//      for the disk). The last one fails when the file is closed
//   2. no permission: a file or a directory that cannot be written
//   3. what the file was before stays: its permissions and its group, a symbolic link to it, a device
//   4. several writers and a reader at the same time: every load gets one complete version
//   5. a program has the file open while it is replaced: it keeps the old version. On Windows it can also stand in the way, then
//      the save waits for a while
//
// usage: test-state-file <model>

#include "common.h"
#include "llama-cpp.h"
#include "llama.h"
#include "src/llama-file-replace.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iterator>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <sddl.h>
#else
#include <csignal>
#include <sys/resource.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace fs = std::filesystem;

namespace {

int n_checks = 0;
int n_failed = 0;

bool check(bool cond, const std::string & msg) {
    n_checks++;
    if (!cond) {
        n_failed++;
        std::printf("  FAIL: %s\n", msg.c_str());
    }
    return cond;
}

std::string read_file(const fs::path & path) {
    std::ifstream f(path, std::ios::binary);
    return { std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>() };
}

void write_file(const fs::path & path, const std::string & data) {
    std::ofstream f(path, std::ios::binary);
    f << data;
    f.close();
    GGML_ASSERT(f.good());
}

std::vector<std::string> list(const fs::path & dir) {
    std::vector<std::string> res;
    for (const auto & entry : fs::directory_iterator(dir)) {
        res.push_back(entry.path().filename().u8string());
    }
    std::sort(res.begin(), res.end());
    return res;
}

// a directory that is removed again
struct temp_dir {
    fs::path path;

    temp_dir() {
        for (int i = 0; ; ++i) {
            path = fs::temp_directory_path() / ("test-state-file-" + std::to_string(ggml_time_us()) + "-" + std::to_string(i));
            if (fs::create_directory(path)) {
                break;
            }
            GGML_ASSERT(i < 100);
        }
    }
    ~temp_dir() {
        std::error_code ec;
        fs::permissions(path, fs::perms::owner_all, ec);
        fs::remove_all(path, ec);
    }
};

struct model_info {
    llama_model * model;
    int           n_vocab;
};

struct context {
    const model_info & m;
    llama_context_ptr  ctx;
    llama_tokens       tokens;

    // a context whose sequence 0 has n_tokens of a text
    context(const model_info & m, int text, int n_tokens) : m(m) {
        llama_context_params cparams = llama_context_default_params();
        cparams.n_ctx           = 256;
        cparams.n_batch         = 256;
        cparams.n_threads       = 1;
        cparams.n_threads_batch = 1;
        ctx.reset(llama_init_from_model(m.model, cparams));
        GGML_ASSERT(ctx != nullptr);

        if (n_tokens > 0) {
            common_batch batch(ctx.get());
            for (int i = 0; i < n_tokens; ++i) {
                tokens.push_back(5 + ((i + 100*text)*7 + (i*i) % 11) % (m.n_vocab - 5));
                batch.add(tokens.back(), i, 0, i + 1 == n_tokens);
            }
            GGML_ASSERT(llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0);
            llama_synchronize(ctx.get());
        }
    }
};

// both functions of the library
struct api {
    const char * name;
    std::function<size_t(const context &, const std::string &)> save; // the size that the function reports, or 1. 0: it failed
    std::function<bool  (context &, const std::string &)>       load; // also sets the tokens
};

const std::vector<api> apis = {
    { "llama_state_save_file",
        [](const context & c, const std::string & path) {
            return llama_state_save_file(c.ctx.get(), path.c_str(), c.tokens.data(), c.tokens.size()) ? 1 : 0;
        },
        [](context & c, const std::string & path) {
            size_t n = 0;
            c.tokens.resize(256);
            const bool ok = llama_state_load_file(c.ctx.get(), path.c_str(), c.tokens.data(), c.tokens.size(), &n);
            c.tokens.resize(ok ? n : 0);
            return ok;
        } },
    { "llama_state_seq_save_file",
        [](const context & c, const std::string & path) {
            return llama_state_seq_save_file(c.ctx.get(), path.c_str(), 0, c.tokens.data(), c.tokens.size());
        },
        [](context & c, const std::string & path) {
            size_t n = 0;
            c.tokens.resize(256);
            const bool ok = llama_state_seq_load_file(c.ctx.get(), path.c_str(), 0, c.tokens.data(), c.tokens.size(), &n) != 0;
            c.tokens.resize(ok ? n : 0);
            return ok;
        } },
};

// the file loads in a new context and has the state of c
bool loads_as(const api & a, const std::string & path, const context & c) {
    context dst(c.m, 0, 0);
    return a.load(dst, path) && dst.tokens == c.tokens &&
           llama_memory_seq_pos_max(llama_get_memory(dst.ctx.get()), 0) == (llama_pos) c.tokens.size() - 1;
}

#ifndef _WIN32
// a limit on the size of the files that this process writes: write() fails as on a full disk
struct file_size_limit {
    struct rlimit old;

    explicit file_size_limit(size_t n_bytes) {
        std::signal(SIGXFSZ, SIG_IGN);
        GGML_ASSERT(getrlimit(RLIMIT_FSIZE, &old) == 0);
        const struct rlimit limit = { (rlim_t) n_bytes, old.rlim_max };
        GGML_ASSERT(setrlimit(RLIMIT_FSIZE, &limit) == 0);
    }
    ~file_size_limit() {
        GGML_ASSERT(setrlimit(RLIMIT_FSIZE, &old) == 0);
    }
};

mode_t mode_of(const fs::path & path) {
    struct stat st = {};
    GGML_ASSERT(stat(path.c_str(), &st) == 0);
    return st.st_mode & 07777;
}

void test_full_disk(const model_info & m, const api & a) {
    temp_dir dir;
    const std::string path = (dir.path / "chat.bin").string();

    const context c_old(m, 1, 60);
    const context c_new(m, 2, 90);

    // the size of the new version, and a first save to a file that does not exist
    const size_t n_saved  = a.save(c_new, path);
    const size_t size_new = fs::file_size(path);
    check(n_saved == 1 || n_saved == size_new, std::string(a.name) + ": it reports " + std::to_string(n_saved) + " of " + std::to_string(size_new) + " bytes");
    const std::string new_bytes = read_file(path);

    check(a.save(c_old, path) && loads_as(a, path, c_old), std::string(a.name) + ": a save over another file");
    const std::string old_bytes = read_file(path);

    for (const size_t limit : { (size_t) 0, (size_t) 1, (size_t) 4096, size_new/2, size_new - 1 }) {
        const std::string what = std::string(a.name) + ": room for " + std::to_string(limit) + " of " + std::to_string(size_new) + " bytes";

        size_t ok;
        {
            const file_size_limit lim(limit);
            ok = a.save(c_new, path);
        }
        check(!ok, what + ": it should fail");
        check(read_file(path) == old_bytes, what + ": the old file changed");
        check(loads_as(a, path, c_old), what + ": the old file does not load");
        check(list(dir.path) == std::vector<std::string> { "chat.bin" }, what + ": something is left behind");

        // there was no file
        const std::string path_none = (dir.path / "none.bin").string();
        {
            const file_size_limit lim(limit);
            ok = a.save(c_new, path_none);
        }
        check(!ok && !fs::exists(path_none), what + ": a file that did not exist: a save that fails leaves one");
    }
    {
        const file_size_limit lim(size_new);
        check(a.save(c_new, path), std::string(a.name) + ": enough room to the byte");
    }
    check(read_file(path) == new_bytes && loads_as(a, path, c_new), std::string(a.name) + ": the new file");
    check(list(dir.path) == std::vector<std::string> { "chat.bin" }, std::string(a.name) + ": something is left behind");
}

void test_permissions(const model_info & m, const api & a) {
    const std::string name = a.name;

    const context c_old(m, 1, 20);
    const context c_new(m, 2, 30);

    temp_dir dir;
    const std::string path = (dir.path / "chat.bin").string();

    // a new file has the permissions that every new file has
    {
        const fs::path other = dir.path / "other";
        write_file(other, "x");
        a.save(c_old, path);
        check(mode_of(path) == mode_of(other), name + ": the permissions of a new file");
        fs::remove(other);
    }

    // the text of a chat stays private
    for (const mode_t mode : { 0600, 0640, 0666, 0604 }) {
        GGML_ASSERT(chmod(path.c_str(), mode) == 0);
        check(a.save(c_new, path) && mode_of(path) == mode, name + ": the permissions of the old file are lost");
    }

    // the group too, if this user has a second one
    std::vector<gid_t> groups(256);
    groups.resize(std::max(0, getgroups((int) groups.size(), groups.data())));
    struct stat st = {};
    GGML_ASSERT(stat(path.c_str(), &st) == 0);
    for (const gid_t group : groups) {
        if (group != st.st_gid && chown(path.c_str(), (uid_t) -1, group) == 0) {
            GGML_ASSERT(chmod(path.c_str(), 0660) == 0);
            check(a.save(c_old, path), name + ": a file of another group");
            GGML_ASSERT(stat(path.c_str(), &st) == 0);
            check(st.st_gid == group && (st.st_mode & 0777) == 0660, name + ": the group of the old file is lost");
            break;
        }
    }

    if (geteuid() == 0) {
        std::printf("  root can write everything: the files that cannot be written are not tested\n");
        return;
    }

    check(a.save(c_old, path), name + ": a save");
    const std::string old_bytes = read_file(path);

    // a file that is protected
    GGML_ASSERT(chmod(path.c_str(), 0444) == 0);
    check(!a.save(c_new, path) && read_file(path) == old_bytes && mode_of(path) == 0444, name + ": a file that is read-only was replaced");
    GGML_ASSERT(chmod(path.c_str(), 0644) == 0);

#ifdef __APPLE__
    // the same with an access control list, which the new version does not get
    if (std::system(("/bin/chmod +a 'everyone deny write' '" + path + "'").c_str()) == 0) {
        check(!a.save(c_new, path) && read_file(path) == old_bytes, name + ": a file that an access control list protects was replaced");
        GGML_ASSERT(std::system(("/bin/chmod -N '" + path + "'").c_str()) == 0);
    }
#endif

    // a directory that does not take the new version
    GGML_ASSERT(chmod(dir.path.c_str(), 0555) == 0);
    const size_t ok = a.save(c_new, path);
    GGML_ASSERT(chmod(dir.path.c_str(), 0755) == 0);
    check(!ok && read_file(path) == old_bytes, name + ": a save into a directory that is read-only");

    check(!a.save(c_new, (dir.path / "missing" / "chat.bin").string()), name + ": a save into a directory that does not exist");
    check(!a.save(c_new, dir.path.string()) && fs::is_directory(dir.path), name + ": a save over a directory");
    check(list(dir.path) == std::vector<std::string> { "chat.bin" }, name + ": something is left behind");
}

void test_links(const model_info & m, const api & a) {
    const std::string name = a.name;

    const context c_old(m, 1, 20);
    const context c_new(m, 2, 30);

    temp_dir dir;
    fs::create_directory(dir.path / "a");
    fs::create_directory(dir.path / "b");
    const fs::path file = dir.path / "a" / "chat.bin";
    const fs::path link = dir.path / "b" / "link.bin";

    // relative to the directory of the link, and a link to a link
    check(a.save(c_old, file.string()), name + ": a save");
    fs::create_symlink(fs::path("..") / "a" / "chat.bin", link);
    fs::create_symlink(link, dir.path / "link.bin");
    check(a.save(c_new, (dir.path / "link.bin").string()), name + ": a save to a link");
    check(fs::is_symlink(link) && fs::is_symlink(dir.path / "link.bin") && !fs::is_symlink(file), name + ": the link was replaced");
    check(loads_as(a, file.string(), c_new), name + ": the file behind the link");

    // a link to a file that does not exist yet
    const fs::path file_2 = dir.path / "a" / "new.bin";
    const fs::path link_2 = dir.path / "b" / "new.bin";
    fs::create_symlink(file_2, link_2);
    check(a.save(c_new, link_2.string()) && fs::is_symlink(link_2) && loads_as(a, file_2.string(), c_new), name + ": a link to a file that does not exist");

    // a link to itself
    const fs::path link_3 = dir.path / "b" / "loop.bin";
    fs::create_symlink("loop.bin", link_3);
    check(!a.save(c_new, link_3.string()) && fs::is_symlink(link_3), name + ": a link to itself");

    check(list(dir.path / "a") == std::vector<std::string> { "chat.bin", "new.bin" }, name + ": something is left behind");

    // a device has no old version, and no new one takes its place
    check(a.save(c_new, "/dev/null"), name + ": a save to /dev/null");
    struct stat st = {};
    check(stat("/dev/null", &st) == 0 && S_ISCHR(st.st_mode), name + ": /dev/null is no device any more");
}
#endif

void test_names(const model_info & m, const api & a) {
    const context c(m, 1, 20);

    temp_dir dir;
    for (const std::string & file : { std::string(251, 'x') + ".bin", std::string("ch\xc3\xa4t \xe2\x82\xac.bin") }) {
        const std::string path = (dir.path / fs::u8path(file)).u8string();
        check(a.save(c, path) && a.save(c, path) && loads_as(a, path, c), std::string(a.name) + ": the name " + file);
    }

    // a name without a directory
    const fs::path cwd = fs::current_path();
    fs::current_path(dir.path);
    const bool ok = a.save(c, "plain.bin") && a.save(c, "plain.bin") && loads_as(a, "plain.bin", c);
    fs::current_path(cwd);
    check(ok && list(dir.path).size() == 3, std::string(a.name) + ": a name without a directory");
}

// several contexts write to one file, while it is read
void test_concurrent(const model_info & m, const api & a) {
    constexpr int n_writers = 3;
    constexpr int n_saves   = 40;

    temp_dir dir;
    const std::string path = (dir.path / "chat.bin").string();

    std::vector<context> writers;
    for (int i = 0; i < n_writers; ++i) {
        writers.emplace_back(m, i + 1, 40 + 30*i);
    }
    check(a.save(writers[0], path), std::string(a.name) + ": a save");

    std::atomic<int> n_running = n_writers;
    std::atomic<int> n_bad     = 0;
    std::vector<std::thread> threads;
    for (int i = 0; i < n_writers; ++i) {
        threads.emplace_back([&, i]() {
            for (int k = 0; k < n_saves; ++k) {
                n_bad += !a.save(writers[i], path);
            }
            n_running--;
        });
    }

    int n_loads = 0;
    int n_mixed = 0;
    context reader(m, 0, 0);
    while (n_running > 0 || n_loads < 10) {
        const bool ok = a.load(reader, path) && std::any_of(writers.begin(), writers.end(), [&](const context & w) {
            return w.tokens == reader.tokens;
        }) && llama_memory_seq_pos_max(llama_get_memory(reader.ctx.get()), 0) == (llama_pos) reader.tokens.size() - 1;
        n_mixed += !ok;
        n_loads++;
    }
    for (auto & t : threads) {
        t.join();
    }

    check(n_bad == 0,   std::string(a.name) + ": " + std::to_string(n_bad) + " saves failed next to other ones");
    check(n_mixed == 0, std::string(a.name) + ": " + std::to_string(n_mixed) + " of " + std::to_string(n_loads) + " loads did not get a complete version");
    check(list(dir.path) == std::vector<std::string> { "chat.bin" }, std::string(a.name) + ": something is left behind");
}

bool throws(const std::function<void()> & f) {
    try {
        f();
    } catch (const std::runtime_error &) {
        return true;
    }
    return false;
}

// the part that the server uses for a file of several parts
void test_replace() {
    temp_dir dir;
    const fs::path file = dir.path / "slot.bin";
    write_file(file, "old version");

    {
        llama_file_replace out(file.u8string());
        check(out.path() != file.u8string() && fs::file_size(fs::u8path(out.path())) == 0, "the new version is another file, and empty");
        write_file(fs::u8path(out.path()), "new");
        check(read_file(file) == "old version", "the old version is there until commit()");
    }
    check(read_file(file) == "old version" && list(dir.path).size() == 1, "without commit() nothing changes");

    {
        llama_file_replace out(file.u8string());
        write_file(fs::u8path(out.path()), "new version");
        check(throws([&]() { out.commit(12); }) && throws([&]() { out.commit(10); }), "a version that does not have its size");
        check(read_file(file) == "old version", "a version that does not have its size replaced the file");
        out.commit(11);
        check(read_file(file) == "new version", "commit()");
        write_file(file, "a later version");
    }
    check(read_file(file) == "a later version" && list(dir.path).size() == 1, "what was put in place stays");

    {
        // the new version is gone, or replaced by something that cannot take the place of a file
        llama_file_replace out(file.u8string());
        fs::remove(fs::u8path(out.path()));
        check(throws([&]() { out.commit(0); }) && read_file(file) == "a later version", "a new version that is gone");
    }

    // a program that reads the file while it is replaced
    {
        const auto reader = llama_file_open_shared(file.u8string());
        std::setvbuf(reader.get(), nullptr, _IONBF, 0);
        char buf[32];
        check(std::fread(buf, 1, 2, reader.get()) == 2, "the first bytes of the file");

        llama_file_replace out(file.u8string());
        write_file(fs::u8path(out.path()), "new version");
        out.commit(11);
        check(read_file(file) == "new version", "the name belongs to the new version while the old one is open");

        const size_t n = std::fread(buf + 2, 1, sizeof(buf) - 2, reader.get());
        check(std::string(buf, 2 + n) == "a later version", "a program that has the file open gets another version");
    }
    check(read_file(file) == "new version" && list(dir.path).size() == 1, "the old version is gone when nobody has it open");

    check(throws([&]() { llama_file_open_shared((dir.path / "none.bin").u8string()); }), "a file that does not exist was opened");
}

#ifdef _WIN32
// another program has the file open so that nobody can replace it, as fopen() does
void test_file_in_use() {
    temp_dir dir;
    const fs::path file = dir.path / "slot.bin";

    struct user {
        FILE *      fp;
        std::thread thread;

        user(const fs::path & path, int ms) : fp(ggml_fopen(path.u8string().c_str(), "rb")) {
            GGML_ASSERT(fp != nullptr);
            thread = std::thread([this, ms]() {
                std::this_thread::sleep_for(std::chrono::milliseconds(ms));
                std::fclose(fp);
            });
        }
        ~user() { thread.join(); }
    };

    for (const bool at_commit : { false, true }) {
        const std::string what = at_commit ? "in use at commit(): " : "in use from the start: ";
        const auto save = [&](const std::string & data, int ms) {
            std::unique_ptr<user> other;
            if (!at_commit) {
                other = std::make_unique<user>(file, ms);
            }
            return !throws([&]() {
                llama_file_replace out(file.u8string());
                write_file(fs::u8path(out.path()), data);
                if (at_commit) {
                    other = std::make_unique<user>(file, ms);
                }
                out.commit(data.size());
            });
        };

        write_file(file, "old version");
        check(save("new version", 300) && read_file(file) == "new version", what + "a save does not wait for a program that is done soon");
        check(!save("newer version", 6000) && read_file(file) == "new version", what + "a program that is not done: the save should fail");
        check(list(dir.path) == std::vector<std::string> { "slot.bin" }, what + "something is left behind");
        check(save("newer version", 0) && read_file(file) == "newer version", what + "the save after it");
    }
}

// the access list of a file as a text
std::string access_list(const fs::path & path) {
    DWORD size = 0;
    GetFileSecurityW(path.c_str(), DACL_SECURITY_INFORMATION, nullptr, 0, &size);
    std::vector<uint64_t> data(size/sizeof(uint64_t) + 1);
    GGML_ASSERT(GetFileSecurityW(path.c_str(), DACL_SECURITY_INFORMATION, data.data(), size, &size));
    char * text = nullptr;
    GGML_ASSERT(ConvertSecurityDescriptorToStringSecurityDescriptorA(data.data(), SDDL_REVISION_1, DACL_SECURITY_INFORMATION, &text, nullptr));
    const std::string res = text;
    LocalFree(text);
    return res;
}

void test_access_list() {
    temp_dir dir;
    const fs::path file = dir.path / "slot.bin";

    const auto save = [&](const std::string & data) {
        return !throws([&]() {
            llama_file_replace out(file.u8string());
            write_file(fs::u8path(out.path()), data);
            out.commit(data.size());
        });
    };
    const auto icacls = [&](const std::string & args) {
        GGML_ASSERT(std::system(("icacls \"" + file.string() + "\" " + args + " > NUL").c_str()) == 0);
    };

    // a new file has the access list that every new file has
    check(save("1"), "a new file");
    write_file(dir.path / "other", "x");
    check(access_list(file) == access_list(dir.path / "other"), "the access list of a new file: " + access_list(file));
    fs::remove(dir.path / "other");

    // what comes from the directory
    const std::string inherited = access_list(file);
    check(save("2") && access_list(file) == inherited, "the access list changed from " + inherited + " to " + access_list(file));

    // one more entry, then only this one: the text of a chat stays private
    icacls("/grant *S-1-5-32-545:R");
    const std::string more = access_list(file);
    check(more != inherited && save("3") && access_list(file) == more, "the access list changed from " + more + " to " + access_list(file));

    icacls("/inheritance:r /grant:r *S-1-3-4:F *S-1-5-32-544:F");
    icacls("/remove:g *S-1-5-32-545");
    const std::string only = access_list(file);
    check(only != more && save("4") && access_list(file) == only, "the access list changed from " + only + " to " + access_list(file));
    check(read_file(file) == "4", "the file with an access list of its own");

    // files that are protected
    icacls("/deny *S-1-1-0:(WD)");
    const std::string denied = access_list(file);
    check(!save("5") && read_file(file) == "4" && access_list(file) == denied, "a file that nobody can write was replaced");
    icacls("/remove:d *S-1-1-0");
    check(save("6") && read_file(file) == "6", "the file can be written again");

    GGML_ASSERT(SetFileAttributesW(file.c_str(), FILE_ATTRIBUTE_READONLY));
    check(!save("7") && read_file(file) == "6", "a file that is read-only was replaced");
    GGML_ASSERT(SetFileAttributesW(file.c_str(), FILE_ATTRIBUTE_NORMAL));

    check(list(dir.path) == std::vector<std::string> { "slot.bin" }, "something is left behind");
}
#endif

} // namespace

int main(int argc, char ** argv) {
    if (argc != 2) {
        std::fprintf(stderr, "usage: %s <model>\n", argv[0]);
        return 1;
    }

    // the saves that fail are logged as errors, they are expected here
    llama_log_set([](ggml_log_level, const char *, void *) {}, nullptr);
    llama_backend_init();

    llama_model_params mparams = llama_model_default_params();
    ggml_backend_dev_t no_devices[] = { nullptr };
    mparams.n_gpu_layers = 0;
    mparams.devices      = no_devices;
    llama_model_ptr model(llama_model_load_from_file(argv[1], mparams));
    GGML_ASSERT(model != nullptr);

    const model_info m = { model.get(), llama_vocab_n_tokens(llama_model_get_vocab(model.get())) };

    test_replace();
#ifdef _WIN32
    test_file_in_use();
    test_access_list();
#endif
    for (const auto & a : apis) {
#ifndef _WIN32
        test_full_disk  (m, a);
        test_permissions(m, a);
        test_links      (m, a);
#endif
        test_names      (m, a);
        test_concurrent (m, a);
    }

    model.reset();
    llama_backend_free();

    std::printf("%s (%d checks, %d failed)\n", n_failed == 0 ? "PASSED" : "FAILED", n_checks, n_failed);
    return n_failed == 0 ? 0 : 1;
}
