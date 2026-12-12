#!/usr/bin/env python3
"""Generates Rust bindings for one Vulkan extension from Khronos' registry (vk.xml).

    python gen_vk_ext.py VK_XML EXTENSION_NAME OUT.rs
    e.g. (in umem/) python tools/gen_vk_ext.py vk.xml VK_EXT_device_generated_commands src/vkext_dgc.rs

The render core uses ash 0.38 (Vulkan 1.3.281), older than some extensions it needs. This takes the
extension's types, enum values and commands from the official registry, never by hand: structures
and unions as `repr(C)`, enums and bitmasks as transparent newtypes, handles, extension values of
core enums, and the command prototypes with a loader. Types the extension uses from the core map to
ash's.

The ABI is checked, not trusted: the generator computes each structure's C layout itself (x86-64
and AArch64 LP64 rules: sizes, alignments, offsets of every member, recursively from the registry)
and writes compile-time assertions that rustc's `repr(C)` layout of the generated and ash types is
exactly that. A mismatch fails the build.
"""
import hashlib
import re
import sys
import xml.etree.ElementTree as ET

# The registry the bindings are made from, pinned: Khronos Vulkan-Docs commit and the file's SHA-256
# (https://raw.githubusercontent.com/KhronosGroup/Vulkan-Docs/<commit>/xml/vk.xml). Another file
# is refused: the bindings come out the same on every machine. Moving to a newer registry is a
# deliberate change of these two lines.
VK_DOCS_COMMIT = '5adf3d5f0c06dabf6c532aa263d2dcade334341a'
VK_XML_SHA256 = 'd78b307a54f5994583ecc37e3ebe92bf88db69e26d9eec54aa8fcb6478999131'

VK_XML, EXT, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
digest = hashlib.sha256(open(VK_XML, 'rb').read()).hexdigest()
if digest != VK_XML_SHA256:
    raise SystemExit(f'{VK_XML}: SHA-256 {digest}, not the pinned registry {VK_XML_SHA256} (Vulkan-Docs {VK_DOCS_COMMIT})')
root = ET.parse(VK_XML).getroot()
header_version = next(t for t in root.find('types') if t.find('name') is not None and t.find('name').text == 'VK_HEADER_VERSION').itertext()
header_version = re.search(r'VK_HEADER_VERSION\s+(\d+)', ''.join(header_version)).group(1)

types = {}
for t in root.find('types'):
    n = t.get('name') or (t.find('name').text if t.find('name') is not None else None)
    if n:
        types.setdefault(n, t)
enums = {e.get('name'): e for e in root.findall('enums')}
commands = {}
for c in root.find('commands'):
    p = c.find('proto')
    if p is not None:
        commands[p.find('name').text] = c
    elif c.get('alias'):
        commands[c.get('name')] = c

ext = next(e for e in root.find('extensions') if e.get('name') == EXT)
ext_number = int(ext.get('number'))
req = list(ext.findall("require"))
ext_types = [t.get('name') for r in req for t in r.findall('type')]
ext_cmds = [c.get('name') for r in req for c in r.findall('command')]
ext_enum_values = [e for r in req for e in r.findall('enum') if e.get('extends')]

# Values the registry adds to the extension's own enums from elsewhere (other extensions, features).
# An <enum> with an offset and no `extnumber` takes the number of the extension whose <require>
# holds it (another extension's values are not this one's).
number_of = {}
for e in root.find('extensions'):
    for r in e.findall('require'):
        for node in r.findall('enum'):
            number_of[id(node)] = int(node.get('extnumber') or e.get('number'))
extra_values = {}
for node in root.iter('enum'):
    x = node.get('extends')
    if x in ext_types and node.get('name'):
        extra_values.setdefault(x, []).append(node)


def snake(name):
    s = re.sub(r'([a-z0-9])([A-Z])', r'\1_\2', name)
    s = re.sub(r'([A-Z]+)([A-Z][a-z])', r'\1_\2', s)
    return s.lower()


def strip_vk(n):
    return n[2:] if n.startswith('Vk') else n


def ext_value(e, default_ext):
    """The numeric value of an <enum> that extends a core enum."""
    if e.get('value') is not None:
        v = e.get('value')
        return int(v, 0) if not v.startswith('"') else v
    if e.get('bitpos') is not None:
        return 1 << int(e.get('bitpos'))
    if e.get('offset') is not None:
        if e.get('extnumber'):
            n = int(e.get('extnumber'))
        elif id(e) in number_of:
            n = number_of[id(e)]
        else:
            raise ValueError(f"{e.get('name')}: offset without an extension number")
        v = 1000000000 + (n - 1) * 1000 + int(e.get('offset'))
        return -v if e.get('dir') == '-' else v
    if e.get('alias'):
        return None
    raise ValueError(e.get('name'))


def category(n):
    t = types.get(n)
    return t.get('category') if t is not None else None


def bitmask_width(n):
    t = types[n]
    if t.get('alias'):
        return bitmask_width(t.get('alias'))
    base = t.find('type').text
    return 64 if base == 'VkFlags64' else 32


def enum_width(n):
    e = enums.get(n)
    return int(e.get('bitwidth', '32')) if e is not None else 32


# ---- C layout (LP64) --------------------------------------------------------------------------
BASE = {'uint8_t': (1, 1), 'int8_t': (1, 1), 'char': (1, 1), 'uint16_t': (2, 2), 'int16_t': (2, 2), 'uint32_t': (4, 4), 'int32_t': (4, 4), 'float': (4, 4),
        'uint64_t': (8, 8), 'int64_t': (8, 8), 'double': (8, 8), 'size_t': (8, 8), 'VkBool32': (4, 4), 'VkDeviceAddress': (8, 8), 'VkDeviceSize': (8, 8),
        'VkFlags': (4, 4), 'VkFlags64': (8, 8), 'VkSampleMask': (4, 4)}


def member_parts(m):
    ty = m.find('type').text
    text = ''.join(m.itertext())
    name = m.find('name').text
    after = text.split(name, 1)[1]
    ptr = text.split(name, 1)[0].count('*')
    const = text.strip().startswith('const')
    arr = None
    if '[' in after:
        e = m.find('enum')
        arr = e.text if e is not None else re.search(r'\[(\d+)\]', after).group(1)
    return ty, name, ptr, const, arr


def array_len(a):
    if a is None:
        return 1
    if a.isdigit():
        return int(a)
    for e in root.iter('enum'):
        if e.get('name') == a and e.get('value'):
            return int(e.get('value').rstrip('U'), 0)
    raise ValueError(a)


def layout(n):
    """(size, align, [(member, offset)])."""
    if n in BASE:
        return BASE[n] + ([],)
    c = category(n)
    t = types[n]
    if t.get('alias'):
        return layout(t.get('alias'))
    if c in ('enum',):
        return (4, 4, []) if enum_width(n) == 32 else (8, 8, [])
    if c == 'bitmask':
        return (4, 4, []) if bitmask_width(n) == 32 else (8, 8, [])
    if c == 'handle':
        return (8, 8, [])
    if c == 'basetype':
        inner = t.find('type')
        return layout(inner.text) if inner is not None else (8, 8, [])
    if c in ('struct', 'union'):
        off, al, size, fields = 0, 1, 0, []
        for m in t.findall('member'):
            ty, name, ptr, _, arr = member_parts(m)
            s, a, _ = (8, 8, []) if ptr else layout(ty)
            s *= array_len(arr)
            al = max(al, a)
            if c == 'struct':
                off = (off + a - 1) // a * a
                fields.append((name, off))
                off += s
            else:
                fields.append((name, 0))
                size = max(size, s)
        total = off if c == 'struct' else size
        total = (total + al - 1) // al * al
        return (total, al, fields)
    raise ValueError(f'layout of {n} ({c})')


# ---- Rust types ---------------------------------------------------------------------------------
RUST_BASE = {'uint8_t': 'u8', 'int8_t': 'i8', 'char': 'core::ffi::c_char', 'uint16_t': 'u16', 'int16_t': 'i16', 'uint32_t': 'u32', 'int32_t': 'i32', 'float': 'f32',
             'uint64_t': 'u64', 'int64_t': 'i64', 'double': 'f64', 'size_t': 'usize', 'void': 'core::ffi::c_void', 'VkBool32': 'vk::Bool32',
             'VkDeviceAddress': 'vk::DeviceAddress', 'VkDeviceSize': 'vk::DeviceSize', 'VkFlags': 'vk::Flags', 'VkFlags64': 'vk::Flags64'}
# Core names ash spells differently.
ASH_NAME = {'VkBufferUsageFlags2': 'BufferUsageFlags2KHR', 'VkPipelineCreateFlags2': 'PipelineCreateFlags2KHR', 'VkShaderCreateFlagsEXT': 'ShaderCreateFlagsEXT'}
ours = set(ext_types)


def rust_ty(ty):
    if ty in RUST_BASE:
        return RUST_BASE[ty]
    if ty in ours:
        return strip_vk(ty)
    return 'vk::' + ASH_NAME.get(ty, strip_vk(ty))


def member_rust(m):
    ty, name, ptr, const, arr = member_parts(m)
    r = rust_ty(ty)
    for k in range(ptr):
        r = ('*const ' if const and k == 0 else '*mut ') + r
    if arr:
        r = f'[{r}; {array_len(arr)}]'
    return snake(name), r, name


out = []
w = out.append
w(f'//! Generated by `tools/gen_vk_ext.py` from Khronos vk.xml (Vulkan-Docs {VK_DOCS_COMMIT},')
w(f'//! SHA-256 {VK_XML_SHA256}, VK_HEADER_VERSION {header_version}) for {EXT}')
w('//! (extension number ' + str(ext_number) + '). Do not edit: run the generator again. The layout')
w('//! assertions at the end compare rustc\'s `repr(C)` layouts with the C layouts the generator')
w('//! computed from the registry; the build fails on any difference.')
w('#![allow(non_camel_case_types, non_snake_case, dead_code, unused_variables, clippy::all)]')
w('use ash::vk;')
w('')
w(f'pub const NAME: &core::ffi::CStr = c"{EXT}";')
w('')

checks = []
for n in ext_types:
    t = types[n]
    c = t.get('category')
    rn = strip_vk(n)
    if t.get('alias'):
        w(f'pub type {rn} = {rust_ty(t.get("alias"))};')
        continue
    if c == 'handle':
        w(f'#[repr(transparent)]\n#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]\npub struct {rn}(pub u64);')
        w(f'impl {rn} {{ pub const NULL: Self = Self(0); }}')
        checks.append((rn, layout(n), []))
    elif c in ('enum', 'bitmask'):
        if c == 'bitmask':
            bits = t.get('requires') or t.get('bitvalues')
            width = bitmask_width(n)
            src = enums.get(bits) if bits else None
        else:
            width = enum_width(n)
            src = enums.get(n)
        base = 'i32' if c == 'enum' else ('u32' if width == 32 else 'u64')
        if c == 'enum' and width == 64:
            base = 'i64'
        w(f'#[repr(transparent)]\n#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]\npub struct {rn}(pub {base});')
        vals = []
        holder = bits if c == 'bitmask' else n
        for e in (list(src) if src is not None else []) + extra_values.get(holder or '', []):
            if e.tag != 'enum' or e.get('alias') or not e.get('name'):
                continue
            v = ext_value(e, ext_number)
            if v is None:
                continue
            vals.append((e.get('name'), v))
        if vals:
            w(f'impl {rn} {{')
            seen = set()
            for name, v in vals:
                if name in seen:
                    continue
                seen.add(name)
                w(f'    pub const {name}: Self = Self({v});')
            w('}')
        checks.append((rn, layout(n), []))
    elif c in ('struct', 'union'):
        kw = 'struct' if c == 'struct' else 'union'
        derive = '#[derive(Clone, Copy)]'
        w(f'#[repr(C)]\n{derive}\npub {kw} {rn} {{')
        fields = []
        stype = None
        for m in t.findall('member'):
            fname, r, cname = member_rust(m)
            if fname == 'type':
                fname = 'ty'
            fields.append((fname, r, cname))
            if m.get('values'):
                stype = m.get('values')
            w(f'    pub {fname}: {r},')
        w('}')
        if c == 'struct':
            # Default: the structure type set, everything else zero (as ash's builders start).
            w(f'impl Default for {rn} {{\n    fn default() -> Self {{\n        // SAFETY: plain C data; zero is valid for every member (null pointers, zero handles).')
            w(f"        let {'mut ' if stype else ''}v: Self = unsafe {{ core::mem::zeroed() }};")
            if stype:
                w(f'        v.s_type = {"STRUCTURE_TYPE_" + stype[len("VK_STRUCTURE_TYPE_"):]};')
            w('        v\n    }\n}')
        lay = layout(n)
        checks.append((rn, lay, [(f, o) for (f, _, cn), (cn2, o) in zip(fields, lay[2])]))
    else:
        raise SystemExit(f'type {n}: category {c} not handled')
    w('')

# Extension values of core enums (structure types, stages, accesses, usages, flags).
w('// Values the extension adds to core enums.')
for e in ext_enum_values:
    x, name = e.get('extends'), e.get('name')
    if e.get('alias'):
        continue
    v = ext_value(e, ext_number)
    target = rust_ty(x.replace('FlagBits', 'Flags'))
    short = name[3:] if name.startswith('VK_') else name
    w(f'pub const {short}: {target} = {target}::from_raw({v});')
# The synchronization2 spellings of the extension's stage and access bits, wherever the registry
# defines them.
for node in root.iter('enum'):
    nm = node.get('name') or ''
    if node.get('extends') in ('VkPipelineStageFlagBits2', 'VkAccessFlagBits2') and 'COMMAND_PREPROCESS' in nm and nm.endswith('_EXT') and not node.get('alias'):
        target = rust_ty(node.get('extends').replace('FlagBits', 'Flags'))
        w(f'pub const {nm[3:]}: {target} = {target}::from_raw({ext_value(node, ext_number)});')
w('')

# Commands.
w('// Commands.')
loader = []
for cn in ext_cmds:
    c = commands[cn]
    if c.get('alias'):
        continue
    proto = c.find('proto')
    ret = proto.find('type').text
    rr = '' if ret == 'void' else f' -> {rust_ty(ret)}'
    params = []
    for p in c.findall('param'):
        if p.get('api') == 'vulkansc':
            continue
        ty, name, ptr, const, arr = member_parts(p)
        r = rust_ty(ty)
        for k in range(ptr):
            r = ('*const ' if const and k == 0 else '*mut ') + r
        params.append(f'{snake(name)}: {r}')
    w(f'pub type PFN_{cn} = unsafe extern "system" fn({", ".join(params)}){rr};')
    loader.append(cn)
w('')
w('/// The extension\'s device commands, loaded with `vkGetDeviceProcAddr`.')
w('#[derive(Clone, Copy)]\npub struct Device {')
for cn in loader:
    w(f'    pub {snake(cn[2:])}: PFN_{cn},')
w('}')
w('')
w('impl Device {')
w('    /// The commands of `device`; `None` if one is missing (the extension not enabled).')
w('    pub fn load(instance: &ash::Instance, device: &ash::Device) -> Option<Device> {')
w('        // SAFETY: the names are the registry\'s; each pointer is cast to its own prototype.')
w('        unsafe {')
w('            let get = |n: &core::ffi::CStr| (instance.fp_v1_0().get_device_proc_addr)(device.handle(), n.as_ptr());')
w('            Some(Device {')
for cn in loader:
    w(f'                {snake(cn[2:])}: core::mem::transmute::<vk::PFN_vkVoidFunction, Option<PFN_{cn}>>(get(c"{cn}"))?,')
w('            })')
w('        }')
w('    }')
w('}')
w('')

# Layout checks, generated and core (ash) types the extension's structures contain.
core_used = set()
for n in ext_types:
    t = types[n]
    if t.get('category') in ('struct', 'union'):
        for m in t.findall('member'):
            ty, _, ptr, _, _ = member_parts(m)
            if not ptr and ty not in ours and category(ty) in ('struct', 'union'):
                core_used.add(ty)
for ty in sorted(core_used):
    lay = layout(ty)
    flds = []
    for m, (cn, o) in zip(types[ty].findall('member'), lay[2]):
        f = snake(cn)
        flds.append(('ty' if f == 'type' else f, o))
    checks.append((rust_ty(ty), lay, flds))
w('// Layouts computed from the registry (LP64), checked against rustc\'s.')
w('const _: () = {')
for rn, (size, align, _), flds in checks:
    w(f'    assert!(core::mem::size_of::<{rn}>() == {size});')
    w(f'    assert!(core::mem::align_of::<{rn}>() == {align});')
    for f, o in flds:
        w(f'    assert!(core::mem::offset_of!({rn}, {f}) == {o});')
w('};')

open(OUT, 'w', encoding='utf-8', newline='\n').write('\n'.join(out) + '\n')
print(f'{OUT}: {len(ext_types)} types, {len(loader)} commands, {len(checks)} layouts checked (vk.xml {header_version})')
