#pragma once

#include <cstddef>
#include <cstdio>
#include <memory>
#include <string>

// fork (modelai): A new version of a file, written next to the old one. commit() puts it in the place of the old one, in one
// step. Until then, and if anything fails (a full disk, a quota, an error that shows only when the file is closed), the old
// version is there as it was.
//
//   llama_file_replace out("chat.bin");
//   // write to out.path(), close it, and check that all of this worked
//   out.commit(n_bytes);
//
// - The new version gets the permissions of the old one, and its owner and group if the system allows it (Windows: the access
//   list). A file that cannot be written is not replaced.
// - A symbolic link stays, the file behind it is replaced. Another hard link to the file keeps the old version.
// - What is not a regular file, like /dev/null, has no old version to keep: path() is the path itself.
// - The directory must be writable, and have room for both versions.
// - A program that has the file open while it is replaced keeps the old version. But on Windows, a program can open a file so that
//   nobody can replace it, and fopen() does that. The constructor and commit() wait up to two seconds for such a program, then they
//   throw. A file from llama_file_open_shared() can be replaced.
// - A process that is killed before commit() leaves the new version behind: llama-state-<16 hex digits>.tmp
struct llama_file_replace {
    // creates the new version, still empty. Throws if that fails
    explicit llama_file_replace(const std::string & path);

    // removes the new version if it was not put in place
    ~llama_file_replace();

    llama_file_replace(const llama_file_replace &) = delete;
    llama_file_replace & operator=(const llama_file_replace &) = delete;

    // where to write to
    const std::string & path() const;

    // Checks the size of the new version, waits until it is on the disk and puts it in place. Throws if any of this fails.
    // After a power failure the file is one of the two versions
    void commit(size_t n_bytes);

private:
    std::string path_dst; // the file to replace, behind the links
    std::string path_tmp; // the new version, empty if there is nothing to put in place
};

struct llama_file_closer {
    void operator()(FILE * file) const { std::fclose(file); }
};

// fork (modelai): Opens a file to read it, and lets llama_file_replace replace it at the same time. Throws if that fails
std::unique_ptr<FILE, llama_file_closer> llama_file_open_shared(const std::string & path);
