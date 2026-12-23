// TODO: what this compiler can do. For now: it refuses every form.
#include <fem/sdk.hpp>

class @class@ : public fem::FormCompiler {
public:
    // Turns a weak form into a shared library of tier T2.
    //
    // in.form().meta(): the form, as a JSON tree. in.elements(), in.rule(): what to compile
    // it for. in.targets(): such as {"cpu"}.
    // Set out.library, a CompiledFormulation: the path and BLAKE3 hash of the library, and
    // the kernels in it. The library answers `kernel.eval`; see fem_module.h.
    void compile(fem::Ctx&, const fem::form_compiler::CompileIn&, fem::form_compiler::CompileOut&) override {
        // TODO: write the code, compile it, and
        //     out.library(fem::CompiledFormulation::with_meta(
        //         {{"library", path}, {"hash", ...}, {"form", ...}, {"kernels", ...}}));
        // A form that the compiler cannot do is refused like this; the kernel then uses
        // its own evaluator and warns.
        throw fem::Error(fem::codes::module::not_implemented, "no form is supported yet");
    }
};

FEM_MODULE(@class@)
