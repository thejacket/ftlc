// MIT License, see LICENSE
// Verify the C declarator and copy-in path independently of C++ overload handling.
typedef struct { unsigned x, y, z; } Grid;
typedef struct { float x, y; } Pair;

__attribute__((import_module("ftlc_abi.dll"), import_name("grid")))
Grid grid_c(Grid, float, double, int, float);
[[gnu::import_module("ftlc_abi.dll"), gnu::import_name("pair_sum")]]
Pair pair_c(Pair, float, double, int, float);

int main(void) {
    Grid original = {3, 5, 7};
    Grid changed = grid_c(original, 1, 2, 3, 4);
    Pair pair = pair_c((Pair){2, 3}, 1, 2, 3, 4);
    return original.x != 3 || changed.x != 4 || changed.y != 7 || changed.z != 14
        || pair.x != 6 || pair.y != 9;
}
