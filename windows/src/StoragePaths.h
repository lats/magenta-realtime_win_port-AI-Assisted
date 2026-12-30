// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <filesystem>
#include <string>
#include <utility>
#include <vector>

namespace mrtwin {
bool onD(const std::filesystem::path& path);
std::filesystem::path verifiedD(const std::filesystem::path& path, bool mustExist = true);
std::wstring environmentValue(const wchar_t* name);

// No global registry/environment changes. All project directories are verified
// on D: before creation. A host process is never modified by childEnvironment.
struct StoragePaths {
    std::filesystem::path windowsDir, root, ini;
    static std::filesystem::path configurationFile();
    static StoragePaths resolve();
    static StoragePaths fromCheckout(const std::filesystem::path& checkout,
                                     const std::filesystem::path& rootOverride = {});
    std::filesystem::path python() const;
    // Creates the known caches/temporary folders, validating all first.
    std::vector<std::pair<std::wstring, std::wstring>> prepareEnvironment() const;
    std::vector<wchar_t> childEnvironment() const;
    void applyStandaloneEnvironment() const;
};
}
