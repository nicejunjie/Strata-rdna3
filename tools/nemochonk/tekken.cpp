// CPU-only binding to the same Tekken v15 implementation as the HIP CLI.
#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include "nc_tekken.hpp"

using Tokenizer = strata::nemochonk::TekkenTokenizer;
namespace {
constexpr char name[] = "strata.Tekken";

Tokenizer* get(PyObject* obj) {
    return static_cast<Tokenizer*>(PyCapsule_GetPointer(obj, name));
}

PyObject* load(PyObject*, PyObject* args) try {
    const char* model;
    if (!PyArg_ParseTuple(args, "s", &model)) return nullptr;
    auto tok = std::make_unique<Tokenizer>();
    std::string err;
    if (!tok->load_auto(model, err)) {
        PyErr_SetString(PyExc_ValueError, err.c_str());
        return nullptr;
    }
    auto obj = PyCapsule_New(tok.get(), name, [](PyObject* p) { delete get(p); });
    if (obj) tok.release();
    return obj;
} catch (const std::exception& e) {
    return PyErr_Format(PyExc_RuntimeError, "%s", e.what());
}

PyObject* ids(const std::vector<int>& tokens) {
    auto list = PyList_New(tokens.size());
    if (!list) return nullptr;
    for (size_t i = 0; i < tokens.size(); ++i) {
        auto n = PyLong_FromLong(tokens[i]);
        if (!n) { Py_DECREF(list); return nullptr; }
        PyList_SET_ITEM(list, i, n);
    }
    return list;
}

PyObject* encode(PyObject*, PyObject* args) try {
    PyObject* obj;
    const char* text;
    Py_ssize_t size;
    if (!PyArg_ParseTuple(args, "Os#", &obj, &text, &size)) return nullptr;
    auto tok = get(obj);
    if (!tok) return nullptr;
    return ids(tok->encode_plain(std::string(text, size)));
} catch (const std::exception& e) {
    return PyErr_Format(PyExc_RuntimeError, "%s", e.what());
}

PyObject* chat(PyObject*, PyObject* args) try {
    PyObject *obj, *rows;
    const char* effort;
    if (!PyArg_ParseTuple(args, "OO!s", &obj, &PyList_Type, &rows, &effort)) return nullptr;
    auto tok = get(obj);
    if (!tok) return nullptr;
    std::vector<Tokenizer::ChatMessage> msgs;
    for (Py_ssize_t i = 0; i < PyList_GET_SIZE(rows); ++i) {
        const char *role, *content, *reasoning;
        Py_ssize_t n, r;
        if (!PyArg_ParseTuple(PyList_GET_ITEM(rows, i), "ss#s#", &role, &content, &n,
                              &reasoning, &r)) return nullptr;
        msgs.push_back({role, std::string(content, n), std::string(reasoning, r), {}});
    }
    return ids(tok->encode_chat_v15_messages(msgs, effort));
} catch (const std::exception& e) {
    return PyErr_Format(PyExc_RuntimeError, "%s", e.what());
}

PyObject* piece(PyObject*, PyObject* args) try {
    PyObject* obj;
    int id;
    if (!PyArg_ParseTuple(args, "Oi", &obj, &id)) return nullptr;
    auto tok = get(obj);
    if (!tok) return nullptr;
    const auto text = tok->decode_token(id);
    return PyBytes_FromStringAndSize(text.data(), text.size());
} catch (const std::exception& e) {
    return PyErr_Format(PyExc_RuntimeError, "%s", e.what());
}

PyMethodDef methods[] = {
    {"load", load, METH_VARARGS, nullptr}, {"encode", encode, METH_VARARGS, nullptr},
    {"chat", chat, METH_VARARGS, nullptr}, {"piece", piece, METH_VARARGS, nullptr},
    {nullptr, nullptr, 0, nullptr}
};
PyModuleDef module = {PyModuleDef_HEAD_INIT, "_nc_tekken", nullptr, -1, methods};
}  // namespace

PyMODINIT_FUNC PyInit__nc_tekken() { return PyModule_Create(&module); }
