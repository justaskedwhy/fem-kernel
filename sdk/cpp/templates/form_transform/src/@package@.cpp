// TODO: what this transform does to a form. For now: it returns the form as it is.
#include <fem/sdk.hpp>

class @class@ : public fem::FormTransform {
public:
    // Rewrites a weak form.
    //
    // in.form().meta(): the form as a JSON tree: trial, test (names of the fields), terms.
    // Set out.form, which the kernel checks like one from a problem file, and out.storage,
    // AuxDecl objects for fields that the new form needs.
    void transform(fem::Ctx&, const fem::form_transform::TransformIn& in,
                   fem::form_transform::TransformOut& out) override {
        fem::json form = in.form().meta();
        // TODO: change form["terms"].
        out.form(fem::WeakForm::with_meta(std::move(form)));
    }
};

FEM_MODULE(@class@)
