#version 460
// The target compression probe's vertex stage (bin/xr-target-probe.rs): one triangle over the whole
// target at the depth of the push block's first word.
layout(push_constant) uniform Push { float z; float pad0; float pad1; float pad2; vec4 color; } p;

void main() {
    vec2 uv = vec2((gl_VertexIndex << 1) & 2, gl_VertexIndex & 2);
    gl_Position = vec4(uv * 2.0 - 1.0, p.z, 1.0);
}
