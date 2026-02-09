import jax
import jax.numpy as jnp
import jax_ffi_template_lib.gpu_ops as gpu_ops
import numpy as np
from jax.core import ShapedArray
from jax.extend.core import Primitive
from jax.interpreters import mlir, xla
from functools import partial

for name, fn in gpu_ops.registrations().items():
    jax.ffi.register_ffi_target(name, fn, platform='CUDA')


def _add_element_aliased_abstract(a, *, scaler):
    return ShapedArray(a.shape, a.dtype)


def _add_element_aliased_lowering(ctx, a, *, scaler):
    return jax.ffi.ffi_lowering('add_element' , operand_output_aliases={0 : 0})(ctx, a, scaler=np.float64(scaler))

def _add_element_abstract(a, *, scaler):
    return ShapedArray(a.shape, a.dtype)

def _add_element_lowering(ctx, a, *, scaler):
    return jax.ffi.ffi_lowering('add_element')(ctx, a, scaler=np.float64(scaler))


_add_element_prim = Primitive('add_element_aliased')
_add_element_prim.def_impl(partial(xla.apply_primitive, _add_element_prim))
_add_element_prim.def_abstract_eval(_add_element_abstract)
mlir.register_lowering(_add_element_prim, _add_element_lowering, platform='cuda')

_add_element_aliased_prim = Primitive('add_element_aliased')
_add_element_aliased_prim.def_impl(partial(xla.apply_primitive, _add_element_aliased_prim))
_add_element_aliased_prim.def_abstract_eval(_add_element_aliased_abstract)
mlir.register_lowering(_add_element_aliased_prim, _add_element_aliased_lowering, platform='cuda')


def add_element(a, scaler=1.0):
    return _add_element_prim.bind(a, scaler=scaler)

def add_element_aliased(a, scaler=1.0):
    return _add_element_aliased_prim.bind(a, scaler=scaler)


# Complex Operation Primitives

def _complex_op_abstract(a, *, scalar, output_size):
    # a_out has same shape as a
    # b_out has shape (output_size,)
    return (ShapedArray(a.shape, a.dtype), ShapedArray((output_size,), a.dtype))

def _complex_op_aliased_lowering(ctx, a, *, scalar, output_size):
    # Output 0 (a_out) aliases Input 0 (a)
    # Note: 'output_size' is used only for shape inference in abstract eval. 
    # C++ derives output size from result buffer.
    return jax.ffi.ffi_lowering('complex_operation', operand_output_aliases={0: 0})(ctx, a, scalar=np.float64(scalar))

def _complex_op_pure_lowering(ctx, a, *, scalar, output_size):
    return jax.ffi.ffi_lowering('complex_operation')(ctx, a, scalar=np.float64(scalar))

_complex_op_aliased_prim = Primitive('complex_op_aliased')
_complex_op_aliased_prim.def_impl(partial(xla.apply_primitive, _complex_op_aliased_prim))
_complex_op_aliased_prim.def_abstract_eval(_complex_op_abstract)
_complex_op_aliased_prim.multiple_results = True
mlir.register_lowering(_complex_op_aliased_prim, _complex_op_aliased_lowering, platform='cuda')

_complex_op_pure_prim = Primitive('complex_op_pure')
_complex_op_pure_prim.def_impl(partial(xla.apply_primitive, _complex_op_pure_prim))
_complex_op_pure_prim.def_abstract_eval(_complex_op_abstract)
_complex_op_pure_prim.multiple_results = True
mlir.register_lowering(_complex_op_pure_prim, _complex_op_pure_lowering, platform='cuda')

def complex_op_aliased(a, scalar=1.0, output_size=4):
    _ , out = _complex_op_aliased_prim.bind(a, scalar=scalar, output_size=output_size)
    return out

def complex_op_pure(a, scalar=1.0, output_size=4):
    _ , out =  _complex_op_pure_prim.bind(a, scalar=scalar, output_size=output_size)
    return out


def _complex_op_void_a_abstract(a, *, scalar, output_size):
    return ShapedArray((output_size,), a.dtype)

def _complex_op_void_a_lowering(ctx, a, *, scalar, output_size):
    return jax.ffi.ffi_lowering('complex_operation_void_a')(ctx, a, scalar=np.float64(scalar))

_complex_op_void_a_prim = Primitive('complex_op_void_a')
_complex_op_void_a_prim.def_impl(partial(xla.apply_primitive, _complex_op_void_a_prim))
_complex_op_void_a_prim.def_abstract_eval(_complex_op_void_a_abstract)
mlir.register_lowering(_complex_op_void_a_prim, _complex_op_void_a_lowering, platform='cuda')

def complex_op_unsafe(a, scalar=1.0, output_size=4):
    return _complex_op_void_a_prim.bind(a, scalar=scalar, output_size=output_size)
