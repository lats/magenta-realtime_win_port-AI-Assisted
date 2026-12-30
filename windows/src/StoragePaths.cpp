// SPDX-License-Identifier: Apache-2.0
#include "StoragePaths.h"
#include "StorageDefaults.h"
#include <juce_core/juce_core.h>
#include <map>
#include <stdexcept>
#include <cwchar>
#include <cstdlib>
#include <string_view>
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>

namespace mrtwin {
namespace fs = std::filesystem;
namespace {
juce::String str(const fs::path& path) { return juce::String(path.wstring().c_str()); }

fs::path parseIni(const fs::path& file) {
    if (!fs::is_regular_file(file) || fs::file_size(file) > 16384)
        throw std::runtime_error("Invalid mrt-storage.ini file.");
    const auto lines = juce::StringArray::fromLines(juce::File(str(file)).loadFileAsString());
    bool section = false, found = false;
    fs::path result;
    for (auto line : lines) {
        line = line.trim();
        if (line.isEmpty() || line.startsWithChar('#') || line.startsWithChar(';')) continue;
        if (line.equalsIgnoreCase("[storage]") && !section) { section = true; continue; }
        const int separator = line.indexOfChar('=');
        if (!section || found || separator < 0
            || !line.substring(0, separator).trim().equalsIgnoreCase("data_root"))
            throw std::runtime_error("Expected [storage] and a single data_root in mrt-storage.ini.");
        auto value = line.substring(separator + 1).trim();
        if (value.isEmpty()) throw std::runtime_error("Empty data_root in mrt-storage.ini.");
        result = fs::path(value.toWideCharPointer());
        found = true;
    }
    if (!found) throw std::runtime_error("Missing data_root in mrt-storage.ini.");
    return result;
}

void createIni(const fs::path& file, const fs::path& root) {
    if (fs::exists(file)) return;
    // CREATE_NEW never truncates an existing user configuration.
    const auto text = juce::String("; Project storage must be an absolute D: path. Restart the host after editing.\r\n"
                                   "[storage]\r\ndata_root = ") + str(root) + "\r\n";
    const auto utf8 = text.toUTF8();
    const auto bytes = static_cast<DWORD>(text.getNumBytesAsUTF8());
    HANDLE handle = CreateFileW(file.c_str(), GENERIC_WRITE, FILE_SHARE_READ, nullptr,
                                CREATE_NEW, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (handle == INVALID_HANDLE_VALUE) {
        if (GetLastError() == ERROR_FILE_EXISTS || GetLastError() == ERROR_ALREADY_EXISTS) return;
        throw std::runtime_error("Could not create D: mrt-storage.ini.");
    }
    DWORD written = 0;
    const bool ok = WriteFile(handle, utf8.getAddress(), bytes, &written, nullptr) && written == bytes;
    CloseHandle(handle);
    if (!ok) {
        DeleteFileW(file.c_str());
        throw std::runtime_error("Could not write D: mrt-storage.ini.");
    }
}

struct EnvironmentLess {
    bool operator()(const std::wstring& a, const std::wstring& b) const noexcept {
        return CompareStringOrdinal(a.c_str(), -1, b.c_str(), -1, TRUE) == CSTR_LESS_THAN;
    }
};
struct EnvironmentBlock {
    LPWCH ptr = GetEnvironmentStringsW();
    ~EnvironmentBlock() { if (ptr) FreeEnvironmentStringsW(ptr); }
    EnvironmentBlock(const EnvironmentBlock&) = delete;
    EnvironmentBlock& operator=(const EnvironmentBlock&) = delete;
    EnvironmentBlock() = default;
};
}

bool onD(const fs::path& path) {
    const auto raw = path.wstring();
    constexpr wchar_t slash = L'\\';
    const size_t start = raw.size() >= 4 && raw[0] == slash && raw[1] == slash
        && raw[2] == L'?' && raw[3] == slash ? 4 : 0;
    return raw.size() >= start + 3 && (raw[start] == L'D' || raw[start] == L'd')
        && raw[start+1] == L':' && (raw[start+2] == slash || raw[start+2] == L'/');
}

fs::path verifiedD(const fs::path& path, bool mustExist) {
    if (!path.is_absolute() || !onD(path))
        throw std::runtime_error("Project paths must be absolute D: paths.");
    for (auto component = path; !component.empty();) {
        const auto attributes = GetFileAttributesW(component.c_str());
        if (attributes != INVALID_FILE_ATTRIBUTES && (attributes & FILE_ATTRIBUTE_REPARSE_POINT)) {
            // A dangling junction/symlink must fail, not be treated as a new directory.
            if (!onD(fs::canonical(component)))
                throw std::runtime_error("Project reparse point resolves outside D:.");
        }
        const auto parent = component.parent_path();
        if (parent == component) break;
        component = parent;
    }
    auto resolved = mustExist ? fs::canonical(path) : fs::weakly_canonical(path);
    if (!onD(resolved)) throw std::runtime_error("Project path resolves outside D:.");
    return resolved;
}

std::wstring environmentValue(const wchar_t* name) {
    DWORD size = GetEnvironmentVariableW(name, nullptr, 0);
    while (size) {
        std::wstring value(size, L'\0');
        const DWORD used = GetEnvironmentVariableW(name, value.data(), size);
        if (used == 0) return {};
        if (used < size) { value.resize(used); return value; }
        size = used;
    }
    return {};
}

StoragePaths StoragePaths::fromCheckout(const fs::path& checkout, const fs::path& rootOverride) {
    const auto windowsDir = verifiedD(checkout);
    if (!fs::is_directory(windowsDir))
        throw std::runtime_error("Invalid Windows port checkout directory.");
    // Validate the INI itself, including junction/symlink redirects, before reading/writing it.
    const auto ini = windowsDir / "mrt-storage.ini";
    verifiedD(ini, false);
    const auto attributes = GetFileAttributesW(ini.c_str());
    if (attributes != INVALID_FILE_ATTRIBUTES &&
        ((attributes & FILE_ATTRIBUTE_REPARSE_POINT) || !fs::is_regular_file(ini)))
        throw std::runtime_error("mrt-storage.ini must be an ordinary file on D:.");
    auto proposed = rootOverride;
    if (proposed.empty()) {
        proposed = fs::exists(ini) ? parseIni(ini) : windowsDir.parent_path().parent_path() / "MagentaRTWindows";
    }
    const auto root = verifiedD(proposed, false);
    // Defer all storage creation until prepareEnvironment().
    return {windowsDir, root, ini};
}

fs::path StoragePaths::configurationFile() {
    const auto checkout = environmentValue(L"MRT_WINDOWS_DIR");
    const auto dir = verifiedD(checkout.empty() ? fs::path(storageDefaults::windowsDir) : fs::path(checkout));
    const auto ini = dir / "mrt-storage.ini";
    verifiedD(ini, false);
    const auto attributes = GetFileAttributesW(ini.c_str());
    if (attributes != INVALID_FILE_ATTRIBUTES &&
        ((attributes & FILE_ATTRIBUTE_REPARSE_POINT) || !fs::is_regular_file(ini)))
        throw std::runtime_error("mrt-storage.ini must be an ordinary file on D:.");
    return ini;
}

StoragePaths StoragePaths::resolve() {
    return fromCheckout(configurationFile().parent_path(), fs::path(environmentValue(L"MRT_DATA_ROOT")));
}

fs::path StoragePaths::python() const {
    const auto candidate = windowsDir / ".venv" / "Scripts" / "python.exe";
    verifiedD(candidate, false);
    if (!fs::is_regular_file(candidate))
        throw std::runtime_error("Missing D: venv; run setup-worker.ps1.");
    const auto p = verifiedD(candidate);
    const auto configured = environmentValue(L"MRT_PYTHON");
    if (!configured.empty() && verifiedD(fs::path(configured)) != p)
        throw std::runtime_error("MRT_PYTHON does not match this checkout's D: venv.");
    if (!fs::is_regular_file(p)) throw std::runtime_error("Missing D: venv; run setup-worker.ps1.");
    return p;
}

std::vector<std::pair<std::wstring, std::wstring>> StoragePaths::prepareEnvironment() const {
    std::vector<std::pair<std::wstring, std::wstring>> result;
    // Validate ALL destinations before making any directories.
    for (const auto& entry : storageDefaults::layout) {
        const auto path = std::wstring_view(entry.relative) == L"." ? root : root / entry.relative;
        verifiedD(path, false);
        result.emplace_back(entry.name, path.wstring());
    }
    verifiedD(ini, false);
    const auto python = windowsDir / ".venv" / "Scripts" / "python.exe";
    verifiedD(python, false);
    for (auto& [name, value] : result) {
        fs::create_directories(fs::path(value));
        value = verifiedD(fs::path(value)).wstring();
    }
    createIni(ini, verifiedD(root));
    result.emplace_back(L"MRT_WINDOWS_DIR", windowsDir.wstring());
    // Standalone can open with no venv in manual/external mode. Validate the
    // actual executable only when a managed worker is requested.
    result.emplace_back(L"MRT_PYTHON", python.wstring());
    return result;
}

std::vector<wchar_t> StoragePaths::childEnvironment() const {
    const auto project = prepareEnvironment();
    EnvironmentBlock inherited;
    if (!inherited.ptr) throw std::runtime_error("Could not read child environment.");
    std::map<std::wstring, std::wstring, EnvironmentLess> entries;
    for (const auto* p = inherited.ptr; *p; p += std::wcslen(p) + 1) {
        const std::wstring line(p);
        const auto split = line.find(L'=', 1); // preserve Windows =D: working-directory entries
        if (split != std::wstring::npos) entries[line.substr(0, split)] = line.substr(split + 1);
    }
    for (const auto& [name, value] : project) entries[name] = value;
    std::vector<wchar_t> block;
    for (const auto& [name, value] : entries) {
        block.insert(block.end(), name.begin(), name.end());
        block.push_back(L'=');
        block.insert(block.end(), value.begin(), value.end());
        block.push_back(L'\0');
    }
    if (block.empty()) block.push_back(L'\0');
    block.push_back(L'\0');
    return block;
}

void StoragePaths::applyStandaloneEnvironment() const {
    for (const auto& [name, value] : prepareEnvironment()) {
        // Only this standalone process, never a global/user environment or DAW.
        // Keep both the C runtime environment and native Win32 environment in sync.
        if (_wputenv_s(name.c_str(), value.c_str()) != 0 ||
            !SetEnvironmentVariableW(name.c_str(), value.c_str()))
            throw std::runtime_error("Could not configure standalone D: storage environment.");
    }
}
}
