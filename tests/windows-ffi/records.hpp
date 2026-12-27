// MIT License, see LICENSE
#pragma once

struct Byte { unsigned char x; };
struct Half { unsigned short x; };
struct Color { unsigned char r, g, b, a; };
struct Float2 { float x, y; };
struct Dim3 { unsigned x, y, z; };
struct Uuid { unsigned char bytes[16]; };
struct Nested { Dim3 dim; Color color; };
struct Three { unsigned char bytes[3]; };
struct Five { unsigned char bytes[5]; };
struct Six { unsigned char bytes[6]; };
struct Seven { unsigned char bytes[7]; };

static_assert(sizeof(Byte) == 1 && sizeof(Half) == 2 && sizeof(Color) == 4 && sizeof(Float2) == 8);
static_assert(sizeof(Dim3) == 12 && sizeof(Uuid) == 16 && sizeof(Nested) == 16);

#define MIXED_PARAMS float a, double b, int c, float d, double e, int f, float g, int h, \
                     double i, int j, float k, int l, double m, int n, float o, int p
#define MIXED_ARGS 1.f, 2., 3, 4.f, 5., 6, 7.f, 8, 9., 10, 11.f, 12, 13., 14, 15.f, 16
#define MIXED_SUM (a + 2*b + 3*c + 4*d + 5*e + 6*f + 7*g + 8*h + 9*i + 10*j + 11*k \
                   + 12*l + 13*m + 14*n + 15*o + 16*p)
