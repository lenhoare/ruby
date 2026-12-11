// small platform helpers
#pragma once

#include <string>
#include <vector>

namespace ruby {

// the command line as UTF-8 strings (Windows hands narrow argv over in the ANSI code page)
std::vector<std::string> utf8_args(int argc, char** argv);
// stdout / stderr take UTF-8 (Windows console code page set to UTF-8)
void utf8_console();

}  // namespace ruby
