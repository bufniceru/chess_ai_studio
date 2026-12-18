Chess state and network
=======================

.. index:: encoding, action space, legal mask, residual network

What the network sees
---------------------

A ``python-chess`` board with its full move stack determines legality,
terminal states and repetition. A compact tensor gives the neural network
a view of that state. It has **119 planes**, each an 8 × 8 grid.

File a is column zero. For White, rank one is row zero. For Black, mirror
the ranks using ``square XOR 56``. Use the **current** player's orientation
for every historical frame. This keeps friendly pawns moving towards larger
row indices and leaves the files unchanged.

.. list-table::
   :header-rows: 1
   :widths: 19 81

   * - Planes
     - Contents
   * - 0–111
     - Eight frames, newest first. Each has six friendly piece planes and
       six opposing planes in pawn, knight, bishop, rook, queen, king order,
       followed by flags for at least two and three occurrences of the frame.
       Missing frames are zero.
   * - 112
     - One for White to move, zero for Black.
   * - 113–116
     - Own kingside and queenside castling rights, then the opponent's rights.
   * - 117
     - One at the oriented en-passant target when present.
   * - 118
     - Halfmove clock divided by 150, clipped at one.

A current frame and seven historical plies cannot encode every possible
repetition history. Search therefore copies the board **with** its stack
and checks terminal results before invoking the network.

How a move gets an index
------------------------

There are 64 possible origins and 73 move types. The policy output has
``64 × 73 = 4,672`` entries. A move's index is ``73 × origin + kind``,
using the oriented origin and zero-based kinds below.

.. list-table::
   :header-rows: 1
   :widths: 18 82

   * - Kinds
     - Mapping
   * - 0–55
     - Eight rays in N, NE, E, SE, S, SW, W, NW order, each with seven
       distances from one to seven. The kind is ``7 × ray + distance − 1``.
   * - 56–63
     - Knight file and rank offsets in order (1, 2), (2, 1), (2, −1),
       (1, −2), (−1, −2), (−2, −1), (−2, 1), (−1, 2).
   * - 64–72
     - Underpromotion to knight, bishop or rook, in that order. Each uses
       three file displacements in order −1, 0, +1.

Castling follows the king's ray. Queen promotions and en passant use the
normal pawn directions. Decoding looks up the requested index in the
current board's legal move map.

.. admonition:: Worked example

   White's e2–e4 starts at square 12. It travels north by two, so its
   kind is 1. Its index is **877**. Black's e7–e5 maps to the same
   index when Black is to move. The board distinguishes the two moves.

From planes to predictions
--------------------------

The input convolution maps 119 channels to the configured width. Each
residual block adds its input to the output of two padded 3 × 3
convolutions with group normalization and a ReLU between them. A final
ReLU follows the addition. Width must be a multiple of four because
normalization uses four groups.

* The **policy head** uses a 1 × 1 convolution with 73 output channels.
  Rearranging the tensor gives one unnormalized score, or logit, per
  action. :doc:`learning` explains legal masking.
* The **value head** uses a 1 × 1 convolution to four channels, a flattened
  256-element vector and a 64-unit hidden layer. Its final hyperbolic
  tangent produces a scalar between −1 and +1 for the player to move.
  A value of zero can represent either an expected draw or balanced
  chances of winning and losing.
