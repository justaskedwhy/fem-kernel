// TODO: the file format. For now: one CSV file per field.
#include <cstdio>
#include <filesystem>
#include <fstream>

#include <fem/sdk.hpp>

class @class@ : public fem::Writer {
public:
    // Called at every output time.
    //
    // in.objects(): the mesh first, then every field at the mesh nodes.
    // in.out_dir(): where the files go. in.step(), in.t().
    // Set out.files: their names, relative to out_dir.
    void write(fem::Ctx&, const fem::writer::WriteIn& in, fem::writer::WriteOut& out) override {
        std::vector<std::string> files;
        // TODO: your format.
        for (const fem::Object& o : in.objects()) {
            if (o.type() != "Field") continue;
            char step[16];
            std::snprintf(step, sizeof step, "_%06d", static_cast<int>(in.step()));
            files.push_back(o.meta().at("name").get<std::string>() + step + ".csv");
            std::ofstream file(std::filesystem::path(in.out_dir()) / files.back());
            file.precision(17);
            for (const double v : o.at("values").span<double>()) file << v << "\n";
            if (!file) throw fem::Error("@id@.io", fem::Category::internal, "cannot write " + files.back());
        }
        out.files(files);
    }
};

FEM_MODULE(@class@)
