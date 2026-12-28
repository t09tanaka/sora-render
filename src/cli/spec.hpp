// `sora-cli spec`: what a program that drives this one needs to know, in few words.
#pragma once

#include <optional>
#include <string_view>

namespace sora::cli {

// The overview for an empty topic; nothing for an unknown one.
std::optional<std::string_view> spec_text(std::string_view topic);

}  // namespace sora::cli
