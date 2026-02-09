import jax
import jax.numpy as jnp
from jax_ffi_template.ops import add_element, add_element_aliased
import warnings

# Suppress warnings about donation if they occur (though usually they are runtime warnings)
warnings.filterwarnings("ignore")

print(f"Devices available: {jax.devices()}")

a = jnp.array([1.0, 2.0, 3.0], dtype=jnp.float32)

# 1. f_used: Input reused, NO aliasing defined
def f_used(a):
    added = add_element(a, scaler=2.0)
    return added + a

# 2. f_used_aliased: Input reused, aliasing IS defined
def f_used_aliased(a):
    added =  add_element_aliased(a, scaler=2.0)
    return added + a

# 3. f: Input NOT reused, NO aliasing defined
def f(a):
    added = add_element(a, scaler=2.0)
    return added

# 4. f_aliased: Input NOT reused, aliasing IS defined
def f_aliased(a):
    added =  add_element_aliased(a, scaler=2.0)
    return added

functions = {
    "f_used (No Alias, Reused)": f_used,
    "f_used_aliased (Alias, Reused)": f_used_aliased,
    "f (No Alias, Not Reused)": f,
    "f_aliased (Alias, Not Reused)": f_aliased,
}

print("\n=== Testing with donate_argnums=(0,) ===\n")

for name, fn in functions.items():
    print(f"--- {name} ---")
    try:
        # JIT with donation
        jitted_fn = jax.jit(fn, donate_argnums=(0,))
        
        # Lower and get HLO
        # We assume 'a' is a fresh buffer for the purpose of analysis
        hlo = jitted_fn.lower(a).compile().as_text()
        
        # Check for copy
        if "copy(" in hlo:
            print("-> COPY DETECTED")
            for line in hlo.splitlines():
                if "copy(" in line:
                    print(f"   {line.strip()}")
        else:
            print("-> NO COPY")

        # Check for aliasing in custom-call
        has_aliasing = "output_to_operand_aliasing" in hlo
        print(f"-> Custom call has aliasing: {has_aliasing}")
        
        # Check main entry parameter aliasing (evidence of successful donation propagation)
        # Usually looking for 'aliasing_output_param' or implicit reuse in the root instruction
        # But absence of copy is the main indicator we are looking for here relative to previous run.
        
    except Exception as e:
        print(f"-> ERROR: {e}")