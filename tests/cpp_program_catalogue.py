"""Use the real compiler catalogue in standalone native contract tests."""


def cpp_string(value):
    encoded = value.encode()
    return 'std::string("' + ''.join(f'\\x{byte:02x}' for byte in encoded) + f'", {len(encoded)})'


def strings(items):
    return "{" + ",".join(cpp_string(item) for item in items) + "}"


def catalogue_setup(data, name="c"):
    window = data["window_stream"]
    lines = [f'{name}.target = {cpp_string(data["target"])}; {name}.profile = {cpp_string(data["profile"])};']
    for engine, entry in data["engines"].items():
        lines.append(f'{name}.engine_of.emplace({cpp_string(entry["family"])}, {cpp_string(engine)});')
        lines.append(f'{name}.keys.emplace({cpp_string(entry["family"])}, program_stream::StreamKeys{{'
                     f'{cpp_string(entry["prefix"])}, {cpp_string(entry.get("submission_prefix", ""))}}});')
    lines.append(f'{name}.image_order = {strings(data["engines"])};')
    lines.append(f'{name}.fields = {strings(window["fields"])};')
    for mode in window["modes"]:
        lines.append(f'{name}.modes.push_back({{{cpp_string(mode["engine"])}, {strings(mode["any"])}}});')
    for fragment, field in window["attachments"].items():
        lines.append(f'{name}.attachments.emplace_back({cpp_string(fragment)}, {cpp_string(field)});')
    lines.append(f'{name}.window_order = {strings(window["compatible"])};')
    for engine, fragments in window["compatible"].items():
        lines.append(f'{name}.compatible.emplace({cpp_string(engine)}, std::set<std::string>{strings(fragments)});')
    return "\n".join(lines)
