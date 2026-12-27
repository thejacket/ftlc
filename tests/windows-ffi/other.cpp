// MIT License, see LICENSE
#include "records.hpp"
extern "C" {
[[gnu::import_module("ftlc_abi.dll"), gnu::import_name("mixed")]]
double test_mixed(MIXED_PARAMS);
}
double other_unit() { return test_mixed(MIXED_ARGS); }
