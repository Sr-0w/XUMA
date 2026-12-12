#version 460
// The target compression probe's pixel stage: the push block's colour.
layout(push_constant) uniform Push { float z; float pad0; float pad1; float pad2; vec4 color; } p;
layout(location = 0) out vec4 o;

void main() {
    o = p.color;
}
