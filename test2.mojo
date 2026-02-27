from python import Python, PythonObject

fn get_pair() raises -> Tuple[PythonObject, PythonObject]:
    var torch = Python.import_module("torch")
    var a = torch.tensor(1)
    var b = torch.tensor(2)
    return Tuple(a, b)

def main():
    var p = get_pair()
    var x = p[0]
    var y = p[1]
    print("ok")
