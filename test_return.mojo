from python import PythonObject

fn test() raises -> (PythonObject, PythonObject):
    return PythonObject(), PythonObject()

def main():
    var a, b = test()
    print("ok")
