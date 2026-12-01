"Define Sphinx build rules"

load("@//bazel:py_rules.bzl", "py_binary")
load("//third_party/rules_sphinx:latex_engine.bzl", "LatexEngineInfo", "latex_engine")

# Borrowed from Rules Go, licensed under Apache 2.
# https://github.com/bazelbuild/rules_go/blob/67f44035d84a352cffb9465159e199066ecb814c/proto/compiler.bzl#L72
def _rel_path_from_workspace_root(file):
    path = file.path
    root = file.root.path
    ws = file.owner.workspace_root
    if path.startswith(root):
        path = path[len(root):]
    if path.startswith("/"):
        path = path[1:]
    if path.startswith(ws):
        path = path[len(ws):]
    if path.startswith("/"):
        path = path[1:]
    return path

def _sphinx_docs_impl(ctx):
    sphinx_input = []

    for include in ctx.files.includes:
        copied_file = ctx.actions.declare_file("sphinx_input/" + _rel_path_from_workspace_root(include))
        ctx.actions.run(
            outputs = [copied_file],
            inputs = [include],
            executable = "cp",
            arguments = [include.path, copied_file.path],
            progress_message = "Copying include %s to %s in sphinx input directory" % (include.path, copied_file.path),
            mnemonic = "CopyInclude",
        )
        sphinx_input.append(copied_file)

    for src in ctx.files.srcs:
        if src.is_source:
            # rst_path becomes the rel path from the build file
            rst_path = src.path.split(src.owner.package)[-1].strip("/")

            # This is declared as file, but actually a directory will be created at that path with the recursive copy
            # action. If we would declare a directory, it would be created already by Bazel.
            copied_file = ctx.actions.declare_file("sphinx_input/" + rst_path)
            ctx.actions.run(
                outputs = [copied_file],
                inputs = [src],
                executable = "cp",
                arguments = [src.path, copied_file.path],
                progress_message = "Copying src %s to %s in sphinx input directory" % (src.path, copied_file.path),
                mnemonic = "CopySrc",
            )
            sphinx_input.append(copied_file)

        else:
            rst_path = _rel_path_from_workspace_root(src)
            if rst_path.endswith(src.owner.name):
                rst_path = rst_path[:-len(src.owner.name)]

            # This is declared as file, but actually a directory will be created at that path with the recursive copy
            # action. If we would declare a directory, it would be created already by Bazel.
            copied_file = ctx.actions.declare_file("sphinx_input/api/" + rst_path)
            src_path_rst = "/".join([src.path, rst_path])
            ctx.actions.run(
                outputs = [copied_file],
                inputs = [src],
                executable = "cp",
                arguments = ["-r", src_path_rst, copied_file.path],
                progress_message = "Copying generated %s to %s in sphinx input directory" % (src.path, copied_file.path),
                mnemonic = "CopyGenSrc",
            )
            sphinx_input.append(copied_file)

    sphinx_src_dir_path = sphinx_input[0].path.split("sphinx_input/")[0] + "sphinx_input/"

    sphinx_output_dir = ctx.actions.declare_directory("html")
    outputs = [sphinx_output_dir]

    env = {}
    latex_deps = []
    if ctx.attr.latex_main:
        latex_toolchain = ctx.attr.latex_main[LatexEngineInfo]
        env = {
            "BAZEL_SPHINX_DVISVGM": latex_toolchain.toolchain.dvisvgm.files.to_list()[0].path,
            "BAZEL_SPHINX_DVISVGM_FONTMAPS": ":".join(latex_toolchain.fontmaps),
            "BAZEL_SPHINX_LATEX": latex_toolchain.toolchain.luahbtex.files.to_list()[0].path,
            "BAZEL_SPHINX_LATEX_FMT": latex_toolchain.fmt.path,
        }
        env.update(latex_toolchain.env)
        latex_deps = latex_toolchain.deps.to_list()

    arguments = [
        "-c",  # Alternative configuration directory, to not have a conf.py file along with content sources.
        ctx.file.conf.path,
        "-q",  # Only warnings and errors are written to standard error.
        "-E",  # Rebuild completely always, don't bother saving states for incremental builds.
        "--keep-going",  # Report every warning or missing reference instead of stopping at the first.
        "-b",  # builder mode ('html')
        "html",
    ]
    if ctx.attr.nitpicky:
        arguments.append("-n")  # Treat missing references as warnings.
    if ctx.attr.warnings_as_errors:
        arguments.append("-W")
    if ctx.attr.separate_doctrees:
        # Sphinx writes pickled doctrees next to the HTML by default. They are build intermediates that differ between
        # runs, so keep them out of the published output.
        doctree_dir = ctx.actions.declare_directory("doctrees")
        outputs.append(doctree_dir)
        arguments.extend(["-d", doctree_dir.path])
    arguments.extend([sphinx_src_dir_path, sphinx_output_dir.path])

    ctx.actions.run(
        inputs = sphinx_input + [ctx.file.conf] + latex_deps,
        outputs = outputs,
        executable = ctx.executable.sphinx_main,
        arguments = arguments,
        progress_message = "Building documentation",
        mnemonic = "SphinxDoc",
        env = env,
    )

    return [DefaultInfo(files = depset([sphinx_output_dir]))]

_sphinx_docs = rule(
    attrs = {
        "conf": attr.label(
            mandatory = True,
            allow_single_file = True,
        ),
        "includes": attr.label_list(
            allow_files = True,
        ),
        "latex_main": attr.label(
            providers = [[LatexEngineInfo]],
        ),
        "nitpicky": attr.bool(
            default = True,
            doc = "Treat missing references as warnings.",
        ),
        "separate_doctrees": attr.bool(
            default = False,
            doc = "Write the pickled doctrees to their own directory instead of into the HTML output.",
        ),
        "sphinx_main": attr.label(
            executable = True,
            cfg = "exec",
        ),
        "srcs": attr.label_list(
            mandatory = True,
        ),
        "warnings_as_errors": attr.bool(
            default = False,
            doc = "Fail the build on any Sphinx warning.",
        ),
    },
    implementation = _sphinx_docs_impl,
)

def sphinx_docs(name, deps, extensions = [], latex_dependencies = [], latex_font_maps = None, **kwargs):
    sphinx_main_name = name + "_sphinx_main"
    py_binary(
        name = sphinx_main_name,
        srcs = ["//third_party/rules_sphinx:sphinx_main.py"],
        visibility = ["//visibility:public"],
        main = "sphinx_main.py",
        deps = deps + extensions,
    )
    if latex_dependencies:
        latex_engine_name = name + "_latex_engine"
        latex_engine(
            name = latex_engine_name,
            dependencies = latex_dependencies,
            font_maps = latex_font_maps,
        )
        kwargs["latex_main"] = latex_engine_name
    _sphinx_docs(name = name, sphinx_main = sphinx_main_name, **kwargs)
