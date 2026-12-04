# ********************************************************************************
# * Copyright (c) 2025-2026 Contributors to the Eclipse Foundation
# *
# * See the NOTICE file(s) distributed with this work for additional
# * information regarding copyright ownership.
# *
# * This program and the accompanying materials are made available under the
# * terms of the Eclipse Public License 2.0 which is available at
# * http://www.eclipse.org/legal/epl-2.0.
# *
# * This Source Code may also be made available under the following Secondary
# * Licenses when the conditions for such availability set forth in the Eclipse
# * Public License, v. 2.0 are satisfied: GNU General Public License, version 2
# * with the GNU Classpath Exception which is
# * available at https://www.gnu.org/software/classpath/license.html.
# *
# * SPDX-License-Identifier: EPL-2.0 OR GPL-2.0 WITH Classpath-exception-2.0
# ********************************************************************************

"""Implements the terminal-sampling evaluator that batches measurement sampling via the Qrisp simulator."""

import jax
import jax.numpy as jnp
import numpy as np

from qrisp._cache_config import qrisp_lru_compilation_cache
from qrisp.jasp.interpreter_tools.abstract_interpreter import (
    eval_jaxpr,
    exec_eqn,
    extract_invalues,
    insert_outvalues,
)
from qrisp.jasp.interpreter_tools.interpreters.control_flow_interpretation import (
    evaluate_while_loop,
)
from qrisp.jasp.primitives import (
    AbstractQuantumState,
    AbstractQubit,
    AbstractQubitArray,
)

# The following function implements the behavior of the jaspify simulator for terminal sampling
# To understand the function consider the result of tracing a simple sampling task

# from qrisp.jasp import *
# from qrisp import *

# def inner_f():
#     qf = QuantumFloat(4)
#     h(qf[0])
#     return qf

# @make_jaxpr
# def main(i):

#     return expectation_value(inner_f, i)()

# print(main(100))

# While the resulting Jaxpr accurately describes a sampling task, the sampling
# is not as scalable as it could be, given the powerfull sampling features of the
# Qrisp simulator.

# When called via @jaspify and terminal_sampling = True, we need some custom logic
# to implement the terminal_sampling behavior.

# The traced Jaxpr contains the "sampling_body_func", which
# is (visually) partioned into three sections:

# 1. The evaluation of the user function, which executes the code of "inner_func"
# 2. The sampling helper 1 function. This function contains the measurement primitives.
# 3. The sampling helper 2 function. This function contains the decoding of the measurement results.

# These functions are evaluated with custom code. Of particular importance is step 2,
# which leverages the fast sampling features of the Qrisp simulator (instead of looping)
# over measurements.

# { lambda a:f64[1]; b:i64[]. let
#     c:f64[] = pjit[
#       name=expectation_value_eval_function
#       jaxpr={ lambda ; d:f64[1] e:i64[]. let
#           _:i64[] _:i64[] f:f64[1] = while[
#             body_jaxpr={ lambda ; g:i64[] h:i64[] i:f64[1]. let
#                 j:i64[] = add g 1
#                 k:QuantumState = jasp.quantum_kernel
#                 _:QuantumState l:f64[1] = pjit[
#                   name=sampling_body_func
#                   jaxpr={ lambda ; m:QuantumState n:i64[] o:f64[1]. let

# -------------------------------------------------------------------------------------

#                       p:QuantumState q:QubitArray r:i64[] _:bool[] = pjit[
#                         name=user_func
#                         jaxpr={ lambda ; s:QuantumState. let
#                             t:QuantumState u:QubitArray = jasp.create_qubits s
#                               4
#                             v:Qubit = jasp.get_qubit u 0
#                             w:QuantumState = jasp.h t v
#                           in (w, u, 0, False) }
#                       ] m

# -------------------------------------------------------------------------------------

#                       x:QuantumState y:i64[] = pjit[
#                         name=sampling_helper_1
#                         jaxpr={ lambda ; z:QuantumState ba:QubitArray. let
#                             bb:QuantumState bc:i64[] = jasp.measure z ba
#                           in (bb, bc) }
#                       ] p q

# -------------------------------------------------------------------------------------

#                       bd:f64[] = pjit[
#                         name=sampling_helper_2
#                         jaxpr={ lambda ; be:i64[] bf:i64[]. let
#                             _:f64[] = convert_element_type[
#                               new_dtype=float64
#                               weak_type=False
#                             ] be
#                             bg:f64[] = pow 2.0 be
#                             bh:f64[] = convert_element_type[
#                               new_dtype=float64
#                               weak_type=False
#                             ] bf
#                             bi:f64[] = mul bh bg
#                           in (bi,) }
#                       ] r y

# -------------------------------------------------------------------------------------

#                       bj:f64[1] = broadcast_in_dim[
#                         broadcast_dimensions=()
#                         shape=(1,)
#                       ] bd
#                       bk:f64[1] = add o bj
#                       bl:QuantumState = jasp.reset x q
#                       _:QuantumState = jasp.delete_qubits bl q
#                     in (x, bk) }
#                 ] k g i
#               in (j, h, l) }
#             body_nconsts=0
#             cond_jaxpr={ lambda ; bm:i64[] bn:i64[] bo:f64[1]. let
#                 bp:bool[] = lt bm bn
#               in (bp,) }
#             cond_nconsts=0
#           ] 0 e d
#           bq:f64[1] = slice[limit_indices=(1,) start_indices=(0,) strides=None] f
#           br:f64[] = squeeze[dimensions=(0,)] bq
#           bs:f64[] = convert_element_type[new_dtype=float64 weak_type=False] e
#           bt:f64[] = div br bs
#         in (bt,) }
#     ] a b
#   in (c,) }


def terminal_sampling_evaluator(sampling_res_type):

    def sampling_eqn_evaluator(eqn, context_dic, eqn_evaluator=exec_eqn):

        invalues = extract_invalues(eqn, context_dic)

        # Extract the shot number
        if sampling_res_type == "ev":
            shots = invalues[-1]
        elif sampling_res_type == "array":
            shots = invalues[-1]
        elif sampling_res_type == "dict":
            shots = invalues[-1]
            if shots == 0:
                invalues[-1] = 1

        # We will use this dictionary to store the sampling results
        meas_res_dic = {}

        # This list will contain information about how many qubits are contained
        # in each QuantumVariable of the returned function
        return_signature = []

        decoded_meas_res = []

        def sampling_body_eqn_evaluator(eqn, context_dic):

            # We only do a single iteration (the actual iteration is performed within)
            # the simulator.
            if eqn.primitive.name == "while":
                return evaluate_while_loop(
                    eqn,
                    context_dic,
                    eqn_evaluator=sampling_body_eqn_evaluator,
                    break_after_first_iter=True,
                )

            if eqn.primitive.name == "jit":
                invalues = extract_invalues(eqn, context_dic)

                function_name = eqn.params["name"]

                # sampling_body_func is called with the ev_eqn_evaluator
                if function_name == "sampling_body_func":
                    outvalues = eval_jaxpr(eqn.params["jaxpr"], eqn_evaluator=sampling_body_eqn_evaluator)(*invalues)
                    insert_outvalues(eqn, context_dic, outvalues)
                    return

                if function_name == "user_func":
                    pass

                # This case describes the logic to use the simulator sampling features.
                # sampling_helper_1 only appears for quantum returns; classical
                # returns bypass the helpers and are handled after the while loop.
                if function_name == "sampling_helper_1":
                    # Collect the qubits to be measured into a single list
                    qubits = []
                    for i in range(len(invalues) - 1):
                        qubits.extend(invalues[i])
                        return_signature.append(len(invalues[i]))

                    # Clear the buffer and copy the state to evaluate the measurement
                    invalues[-1].apply_buffer()
                    quantum_state = invalues[-1].copy()

                    # Evaluate the measurement
                    # This returns a dictionary of the form {label int : count int}
                    # if shots is an int. If shots is None, count int instead is a
                    # float representing the probability.

                    meas_res_dic.update(quantum_state.multi_measure(qubits, shots))

                    if shots is None:
                        # Round to prevent floating point errors of the simulation
                        norm = 0
                        for k, v in meas_res_dic.items():
                            meas_res_dic[k] = np.round(v, decimals=7)
                            norm += meas_res_dic[k]

                        for k, v in meas_res_dic.items():
                            meas_res_dic[k] = v / norm

                    outvalues = [0] * len(eqn.outvars)
                    insert_outvalues(eqn, context_dic, outvalues)

                # sampling_helper_2 only appears for quantum returns; classical
                # returns bypass the helpers and are handled after the while loop.
                #
                # Each int in the values of meas_res_dic represents the values
                # of all QuantumVariables.  We therefore need to "split" the
                # ints into the appropriate parts and decode them.
                # Splitting means turning the int "1001001" into "100" and "1001".
                if function_name == "sampling_helper_2":
                    n_outputs = len(eqn.params["jaxpr"].jaxpr.outvars)

                    # "array" and "dict" mode: decoded outcome -> count (or
                    # probability).  Distinct measurement results can decode
                    # to the same outcome (e.g. under a post_processor that is
                    # not injective), so their weights are summed.
                    outcome_weights = {}
                    # "array" mode: one dtype per decoder output, taken from
                    # the first decoded outcome, so that each output keeps the
                    # dtype its decoder produced.
                    leaf_dtypes = None
                    # "ev" mode: one running weighted sum per decoder output.
                    ev_sums = [0] * n_outputs

                    # Compile the decoder
                    decoder = decoder_compiler(eqn.params["jaxpr"], eqn_evaluator)

                    # Iterate through the sampled values
                    for k, v in meas_res_dic.items():
                        # We now evaluate the function that was previously traced
                        # to perform the decoding.  The first few arguments of
                        # this function are the integers to be decoded.
                        #
                        # We therefore use the traced Jaspr to perform the
                        # decoding by modifying the input values.
                        new_invalues = list(invalues)
                        j = 0
                        for i in range(len(return_signature)):
                            # Split the integers into intervals ranging from
                            # j to j + return_signature[i]
                            new_invalues[len(invalues) - len(return_signature) + i] = (
                                k & ((2 ** (return_signature[i]) - 1) << j)
                            ) >> j
                            j += return_signature[i]

                        # Evaluate the decoder
                        outvalues = decoder(*new_invalues)

                        # Treat a single output like a one-element tuple.  Outputs
                        # may be arrays (e.g. a decoded QuantumArray), so the
                        # keys are built via _outcome_key instead of .item().
                        if n_outputs == 1:
                            outvalues = (outvalues,)
                        outvalues = [np.asarray(x) for x in outvalues]

                        if sampling_res_type == "ev":
                            # Promote before weighting so integer products cannot overflow int64.
                            ev_sums = [
                                acc + x.astype(np.promote_types(x.dtype, np.float64)) * v
                                for acc, x in zip(ev_sums, outvalues)
                            ]
                            continue

                        if leaf_dtypes is None:
                            leaf_dtypes = [x.dtype for x in outvalues]

                        key = tuple(_outcome_key(x) for x in outvalues)
                        outcome_weights[key] = outcome_weights.get(key, 0) + _to_python_weight(v)

                    if sampling_res_type == "array":
                        keys = list(outcome_weights)
                        counts = np.array(list(outcome_weights.values()))
                        # A single permutation shared by every column: the
                        # values of one shot belong together, so shuffling
                        # the columns independently would destroy the
                        # correlation between the sampled outputs.
                        perm = np.random.permutation(int(counts.sum()))
                        # Stacking the i-th key entries gives an array of shape
                        # (len(keys), *leaf_shape); np.repeat expands it to one
                        # row per shot.
                        decoded_meas_res.extend(
                            np.repeat(np.array([key[i] for key in keys], dtype=dt), counts, axis=0)[perm]
                            for i, dt in enumerate(leaf_dtypes)
                        )
                    elif sampling_res_type == "ev":
                        # One mean per decoder output, matching the outputs of
                        # expectation_value_eval_function leaf by leaf.
                        decoded_meas_res.extend(jnp.asarray(acc / shots) for acc in ev_sums)
                    elif sampling_res_type == "dict":
                        if n_outputs == 1:
                            outcome_weights = {key[0]: w for key, w in outcome_weights.items()}
                        # Sort the counts such that the most probable values
                        # come first.
                        sampling_res = dict(sorted(outcome_weights.items(), key=_outcome_sort_key))
                        sampling_res = dict(sorted(sampling_res.items(), key=lambda item: -item[1]))
                        decoded_meas_res.append(sampling_res)

            return eqn_evaluator(eqn, context_dic)

        # Execute the above defined interpreter
        sampling_body_jaxpr = eqn.params["jaxpr"].jaxpr

        outvalues = eval_jaxpr(sampling_body_jaxpr, eqn_evaluator=sampling_body_eqn_evaluator)(*invalues)

        if not isinstance(outvalues, (list, tuple)):
            outvalues = [outvalues]

        # If decoded_meas_res is still empty, the pure-classical path was
        # taken (sampling_helper_2 was never called).  Terminal sampling
        # cannot handle this — raise instead of silently tiling.
        if not decoded_meas_res:
            raise ValueError(
                "Terminal sampling does not support classical "
                "return values. Use terminal_sampling=False "
                "to sample with classical returns."
            )

        insert_outvalues(eqn, context_dic, decoded_meas_res)

    return sampling_eqn_evaluator


def _outcome_key(value):
    """Return a hashable representation of one decoded output.

    Scalars become plain Python values.  Array-valued outputs (e.g. a decoded
    :ref:`QuantumArray <QuantumArray>`) become an ``OutcomeArray``, the
    hashable array type that ``QuantumArray.get_measurement`` uses as well.
    """
    from qrisp.core import OutcomeArray

    if value.ndim == 0:
        return value.item()
    return OutcomeArray(value)


def _outcome_sort_key(item):
    """Sort key ordering the items of a result dict by their outcome."""
    key = item[0]
    parts = key if isinstance(key, tuple) else (key,)
    return tuple(tuple(p.ravel().tolist()) if isinstance(p, np.ndarray) else p for p in parts)


def _to_python_weight(v):
    """Turn a count or probability into a plain Python ``int`` or ``float``."""
    # An exact type check: np.float64 subclasses float, but should be converted.
    if type(v) in (int, float):
        return v
    if v.dtype in (np.float64, np.float32):
        return float(v.item())
    if v.dtype in (np.int32, np.int64):
        return int(v.item())
    raise TypeError(f"Unexpected sampling weight of type {type(v).__name__}")


# LRU cache controlled by QRISP_COMPILATION_CACHE_SIZE env var
@qrisp_lru_compilation_cache
def decoder_compiler(jaxpr, eqn_evaluator):
    """This function compiles the decoder using the Jax pipeline into a binary
    such that it can be evaluated fast. This is important because the decoding
    step can become a critical bottleneck in some sampling based simulations.

    There are a couple of problems that can arise here.

    1. If the decoder is something really trivial, it might be faster to just
       call it via the interpreter because there is compile time overhead.

    2. Some decoders need the size of the corresponding QuantumVariable. The size
       is however accessed through the "jasp.get_size" primitive, which in turn
       needs access to the AbstractQubitArray. It can therefore happen that
       the decoder-Jaxpr contains not only classical elements but also quantum.
       Since there is no "default" implementation on how Jax compiles them into
       a binary, an error is produced.

    The first problem is circumvented by statically checking if the jaxpr exceeds
    a certain number of equations. This is not a guarantee that the decoder would
    infact be trivial because the equations could also contain sub-jaxprs, but
    it serves as a cheap and powerfull guestimate.

    The second problem is solved by replacing all occurences of AbstractQubitArrays
    simply with their actual length (i.e. the corresponding arguments are no longer
    quantum but a simple, classical integer) and also modifying the behavior of the
    jasp.get_size primitive to simply return that integer.

    """

    # Modify the interpretation behavior of the jasp.get_size primitive to simply
    # return it's input
    def new_eqn_evaluator(eqn, context_dic):
        if eqn.primitive.name == "jasp.get_size":
            context_dic[eqn.outvars[0]] = context_dic[eqn.invars[0]]
        else:
            return eqn_evaluator(eqn, context_dic)

    # Decide, whether to compile the evaluator
    if len(jaxpr.eqns) > 10:
        compiled_evaluator = jax.jit(eval_jaxpr(jaxpr, eqn_evaluator=new_eqn_evaluator))
    else:
        compiled_evaluator = eval_jaxpr(jaxpr, eqn_evaluator=new_eqn_evaluator)

    # This function wraps the compiled_evaluator by replacing all parameters that
    # are of type AbstractQubitArray by the actual length.
    def decoder(*args):

        new_args = []

        for i in range(len(args)):
            if isinstance(jaxpr.jaxpr.invars[i].aval, AbstractQubitArray):
                new_args.append(len(args[i]))
            elif isinstance(jaxpr.jaxpr.invars[i].aval, (AbstractQubit, AbstractQuantumState)):
                raise Exception(f"Found quantum type {jaxpr.jaxpr.invars[i].aval} in decoder implementation")
            else:
                new_args.append(args[i])

        return compiled_evaluator(*new_args)

    return decoder
