#version 460
#extension GL_EXT_buffer_reference : require
#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require
// Indexed fetch: each vertex stores its fetched attribute at out[gl_VertexIndex], so a wrong index
// or attribute fetch leaves a wrong or zero word. Rasterisation is discarded.
layout(location = 0) in uint attr;
layout(buffer_reference, std430, buffer_reference_align = 4) buffer Words { uint w[]; };
layout(push_constant) uniform P { uint64_t dst; } p;
void main() {
    Words(p.dst).w[gl_VertexIndex] = attr;
    gl_Position = vec4(0.0, 0.0, 0.0, 1.0);
    gl_PointSize = 1.0;
}
