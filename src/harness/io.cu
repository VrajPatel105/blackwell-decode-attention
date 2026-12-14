// read and load and return the shapes and tensors from bin files and meta.txt.
#include <iostream>
#include <string>
#include <io.cuh>
#include <fstream>
#include <regex>
#include <vector>
#include <sstream>
#include <filesystem>
#include <cstdlib>
using namespace std;

template <typename T>
void read_bin(const string& path, vector<T>& out, size_t count) {
    uintmax_t expected = count * sizeof(T);
    uintmax_t actual = filesystem::file_size(path);
    if (actual != expected) {
        cerr << path << ": expected " << expected
             << " bytes, got " << actual << endl;
        exit(1);
    }
    out.resize(count);
    ifstream f(path, ios::binary);
    f.read(reinterpret_cast<char*>(out.data()), expected);
    if (!f) {
        cerr << "failed to read " << path << endl;
        exit(1);
    }
}

Fixture load_fixture(const string& folder){ 

    Fixture f;

    ifstream myfile(folder + "/meta.txt");

    string line;
    regex re(R"(shape=\(([^)]*)\))");
    smatch m;

    vector<string> s = {"q", "k", "v", "expected"};
    int i = 0;
    if(!myfile.is_open()){
        cerr << "Error opening file!" << std::endl;
        exit(1);
    }
    while (getline(myfile, line)) {
        smatch m;
        if (regex_search(line, m, re)) {
            string curr_shape = m[1];

            if(i == 1){
                // this is K shape
                string token;
                istringstream shape_string(curr_shape);
                getline(shape_string, token, ',');
                f.H = stoi(token);
                getline(shape_string, token, ',');
                f.L = stoi(token);
                getline(shape_string, token, ',');
                f.D = stoi(token);
            }

            i++;
        }
    }

    // for bin
    read_bin(folder + "/q.bin", f.q, (size_t)f.H * f.D);
    read_bin(folder + "/k.bin", f.K, (size_t)f.H * f.L * f.D);
    read_bin(folder + "/v.bin", f.V, (size_t)f.H * f.L * f.D);
    read_bin(folder + "/expected.bin", f.expected, (size_t)f.H * f.D);

    return f;
}


PagedFixture load_paged_fixture(const string& folder){

    PagedFixture f{};

    ifstream meta(folder + "/meta.txt");
    if(!meta.is_open()){
        cerr << "cannot open " << folder << "/meta.txt" << endl;
        exit(1);
    }

    regex q_shape(R"(q\.bin: shape=\((\d+), (\d+)\))");
    string line;
    while (getline(meta, line)) {
        smatch m;
        if (line.rfind("L=", 0) == 0)                     f.L = stoi(line.substr(2));
        else if (line.rfind("block_size=", 0) == 0)       f.block_size = stoi(line.substr(11));
        else if (line.rfind("num_total_blocks=", 0) == 0) f.num_total_blocks = stoi(line.substr(17));
        else if (regex_search(line, m, q_shape)) {
            f.H = stoi(m[1]);
            f.D = stoi(m[2]);
        }
    }

    // the kernel has BLOCK_SIZE = 64 compiled in
    if (f.block_size != 64) {
        cerr << folder << ": block_size is " << f.block_size << ", kernel expects 64" << endl;
        exit(1);
    }

    size_t pool  = (size_t)f.num_total_blocks * f.H * f.block_size * f.D;
    size_t scale = (size_t)f.num_total_blocks * f.H;
    size_t used  = (f.L + f.block_size - 1) / f.block_size;

    read_bin(folder + "/q.bin", f.q, (size_t)f.H * f.D);
    read_bin(folder + "/k_pool.bin", f.K_pool, pool);
    read_bin(folder + "/v_pool.bin", f.V_pool, pool);
    read_bin(folder + "/k_scale.bin", f.k_scale, scale);
    read_bin(folder + "/v_scale.bin", f.v_scale, scale);
    read_bin(folder + "/block_table.bin", f.block_table, used);
    read_bin(folder + "/expected.bin", f.expected, (size_t)f.H * f.D);

    return f;
}


#ifdef IO_TEST
int main() {
    Fixture f = load_fixture("fixtures/len_100");
    cout << f.H << " " << f.L << " " << f.D << "\n"
         << f.q.size() << " " << f.K.size() << " " << f.V.size() << " "
         << f.expected.size() << "\n";
}
#endif