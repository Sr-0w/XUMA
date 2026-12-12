#version 460
// The offline draw check's vertex stage (bin/xr-draw-probe.rs): one triangle over the whole target,
// an opaque white vertex colour and texture coordinates across the texture, in the locations the
// title's user interface shaders read.
layout(location = 0) out vec4 color;
layout(location = 1) out vec2 uv;

void main() {
    uv = vec2((gl_VertexIndex << 1) & 2, gl_VertexIndex & 2);
    color = vec4(1.0);
    gl_Position = vec4(uv * 2.0 - 1.0, 0.0, 1.0);
}
