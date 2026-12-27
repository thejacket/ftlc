// MIT License, see LICENSE
#if __has_attribute(import_module) != EXPECT || __has_attribute(__import_name__) != EXPECT \
    || __has_attribute(export_name) != EXPECT || __has_c_attribute(gnu::import_module) != EXPECT \
    || __has_c_attribute(clang::import_name) != EXPECT || __has_c_attribute(__clang__::export_name) != EXPECT
#error incorrect host attribute detection
#endif
#if __has_c_attribute(import_module) || __has_c_attribute(other::export_name)
#error unexpected unqualified or unknown namespace
#endif
_Static_assert(__has_attribute(import_name) == EXPECT);
#if EXPECT && defined(__ftl_windows__)
__attribute__((import_module("KERNEL32.dll"), import_name("GetCurrentProcessId"))) unsigned pid(void);
[[gnu::import_module("KERNEL32.dll"), gnu::import_name("GetCurrentProcessId")]] unsigned pid(void);
int main(void) { return pid() == 0; }
#else
int main(void) { return 0; }
#endif
