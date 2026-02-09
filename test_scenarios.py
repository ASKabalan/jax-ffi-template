import jax
import jax.numpy as jnp
from jax_ffi_template.ops import complex_op_aliased, complex_op_pure, complex_op_unsafe
import numpy as np
import warnings

# Suppress warnings
warnings.filterwarnings("ignore")

# Setup
scalar = 2.0
a_init = np.array([1.0, 2.0, 3.0], dtype=np.float32)
output_size = 4

print(f"Devices: {jax.devices()}")

def run_test(primitive_name, donate, reuse):
    print(f"\n=== Test: Primitive={primitive_name}, Donate={donate}, Reuse={reuse} ===")
    
    if primitive_name == 'Aliased':
        op = complex_op_aliased
    elif primitive_name == 'Pure':
        op = complex_op_pure
    else:
        op = complex_op_unsafe
    
    # Define function
    if reuse:
        def f(a):
            b_out = op(a, scalar=scalar, output_size=output_size)
            return b_out, a
    else:
        def f(a):
            b_out = op(a, scalar=scalar, output_size=output_size)
            return b_out
            
    # JIT
    donate_argnums = (0,) if donate else ()
    
    jitted = jax.jit(f, donate_argnums=donate_argnums)
    
    # Run
    a_jax = jnp.array(a_init)
    
    # Compile and get HLO
    try:
        hlo = jitted.lower(a_jax).compile().as_text()
    except Exception as e:
        print(f"Compilation Error: {e}")
        return

    # Execute
    try:
        res = jitted(a_jax)
        if isinstance(res, (list, tuple)):
            _ = [x.block_until_ready() for x in res]
        else:
            res.block_until_ready()
            res = (res,)
    except Exception as e:
        print(f"Execution Error: {e}")
        return

    # Expected
    expected_a_out = a_init + scalar
    sum_a_out = np.sum(expected_a_out)
    expected_b_out = np.array([sum_a_out + float(i) for i in range(output_size)], dtype=np.float32)

    # Analyze Results
    b_out_val = res[0]
    # Check B
    try:
        np.testing.assert_allclose(b_out_val, expected_b_out, rtol=1e-5)
        print("-> Result Correctness (B): PASS")
    except AssertionError as e:
        print(f"-> Result Correctness (B): FAIL\n   Expected: {expected_b_out}\n   Got: {b_out_val}")
    
    if reuse:
        a_reused_val = res[1]
        try:
            np.testing.assert_allclose(a_reused_val, a_init, rtol=1e-5)
            print("-> Input Preservation (Reuse): PASS (Original 'a' preserved)")
        except AssertionError:
            if np.allclose(a_reused_val, expected_a_out, rtol=1e-5):
                    print("-> Input Preservation (Reuse): CRITICAL FAIL (Saw Modified 'a' - Side Effect Leak)")
            else:
                    print(f"-> Input Preservation (Reuse): FAIL - Modified to unknown value")
    
    # Check HLO for Copy
    has_copy = "copy" in hlo
    print(f"-> HLO Copy Detected: {has_copy}")
    if has_copy:
        for line in hlo.splitlines():
            if "copy" in line.lower():
                print(f"   {line.strip()}")
                break

# Matrix
primitives = ['Aliased', 'Pure', 'Unsafe']
donations = [False, True]
reuses = [False, True]

for p in primitives:
    for d in donations:
        for r in reuses:
            run_test(p, d, r)