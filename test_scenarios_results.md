# JAX FFI Aliasing and Donation: 16-Case Analysis (Simplified)

We tested three primitives operating on input `a` (and producing `b_out`, and optionally `a_out`):
1.  **Aliased**: `operand_output_aliases={0: 0}`.
2.  **Pure**: No aliases.
3.  **Unsafe**: Modifies `a` in-place but **NO** aliases declared.

### Results Summary

| Primitive | Donate `a`? | Reuse `a`? | Result Correct? | Input Preserved? | HLO Input Copy? | Notes |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Aliased** | No | No | PASS | N/A | **YES** | Safety copy. |
| **Aliased** | No | Yes | PASS | PASS | **YES** | Safety copy. |
| **Aliased** | **Yes** | **No** | **PASS** | N/A | **NO** | **Ideal In-Place.** |
| **Aliased** | Yes | Yes | PASS | PASS | **YES** | Reuse forces copy. |
| **Pure** | No | No | PASS | N/A | NO | No modification -> No copy. |
| **Pure** | No | Yes | PASS | PASS | NO* | No input copy. |
| **Pure** | Yes | No | PASS | N/A | NO* | No input copy. |
| **Pure** | Yes | Yes | PASS | PASS | **YES** | Safety copy (Donation + Reuse). |
| **Unsafe** | No | No | PASS | N/A | NO | **Dangerous.** Logic error waiting to happen. |
| **Unsafe** | No | **Yes** | PASS | **FAIL (Leak)** | NO | **CRITICAL.** JAX assumes read-only. Kernel modifies. User gets corrupted data. |
| **Unsafe** | Yes | No | PASS | N/A | NO | **Dangerous.** |
| **Unsafe** | **Yes** | **Yes** | PASS | **FAIL (Leak)** | **NO** | **CRITICAL.** JAX optimizes away copy. User gets corrupted data. |

### Conclusion
Always declare `operand_output_aliases` if your kernel writes to an input. Failing to do so breaks JAX's safety guarantees and leads to silent data corruption when inputs are reused.
