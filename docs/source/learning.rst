Search and learning
===================

For every position the network answers two different questions. **Policy**
suggests which legal moves to investigate. **Value** predicts the eventual
outcome for the side to move. Search combines the two. The finished game
provides the result used for training.

.. contents:: On this page
   :local:
   :depth: 1

.. index:: softmax, policy, value, legal mask

Legal probabilities
-------------------

Let :math:`L(s)` be the legal moves at state :math:`s` and
:math:`\ell_a` the :doc:`network logit <representation>` for move :math:`a`.
For a legal move, the network prior is

.. math::

   P(a\mid s) = \frac{\exp(\ell_a-m)}
      {\sum_{b\in L(s)} \exp(\ell_b-m)}, \qquad
   m=\max_{b\in L(s)} \ell_b .

All illegal moves have probability zero. Subtracting the maximum avoids
overflow while preserving the ratios. Training also normalizes the logits
over legal moves. An illegal move with a high network score cannot take
probability mass from a legal move.

.. index:: PUCT, MCTS, Dirichlet noise

PUCT and the value sign
-----------------------

A fresh Monte Carlo tree search (MCTS) expands the root and makes the
configured number of simulations. Each simulation selects moves until it
reaches a leaf, evaluates the leaf, and updates the path back to the root.
A terminal leaf uses the rule result. A nonterminal leaf uses the network.

Each node stores its own player's sum of values, :math:`W`, and count of
visits, :math:`N`. Write :math:`Q=W/\max(1,N)`. An unvisited node has
zero accumulated value. At a parent with :math:`N_p` visits, select the
child maximizing

.. math::

   U(a)=-Q_a + c_{\mathrm{puct}}\,P_a
           \frac{\sqrt{N_p+1}}{1+N_a} .

The child belongs to the opponent, so a child value of −0.30 is worth
+0.30 to the parent. The sign flips at every ply during backup. For
example, after delivering mate the child has value −1, so that move
returns +1 to its parent.

The second term favors promising moves that have received few visits.
Increasing ``cpuct`` increases this exploration bonus. The prior can
include root noise in self-play.

.. admonition:: Worked example with two legal moves

   Suppose the parent has 16 visits. A has a prior of 0.60, 12 visits
   and child value −0.30. B has a prior of 0.40, four visits and child
   value −0.12. At the default exploration constant of 1.5, their scores
   are 0.585 and 0.615. The next simulation explores B even though A has
   the larger estimated return.

.. raw:: html

   <section class="experiment" id="puct-lab" aria-label="Two-move PUCT example">
     <div class="lab-heading">Which move gets the next visit?</div>
     <label for="cpuct">Exploration constant <output id="cpuct-value" for="cpuct">1.50</output></label>
     <input type="range" min="0.05" max="4" step="0.05" value="1.5" id="cpuct">
     <div class="bar-labels"><span>Parent's return</span><span>Exploration bonus</span></div>
     <div class="move-bar"><b>A</b><div class="track"><i></i><i></i></div><output id="score-a">0.585</output></div>
     <div class="move-bar"><b>B</b><div class="track"><i></i><i></i></div><output id="score-b">0.615</output></div>
     <p id="choice" aria-live="polite">The next simulation selects B.</p>
   </section>

This example changes the selection of a **simulation**. The move played
on the board depends on the final visit counts.

Noise, visits and temperature
------------------------------

At the root of a self-play search, a random vector :math:`\eta` divides
one unit of mass among the legal moves. The app mixes it with the network
prior using the weight :math:`\varepsilon` set by ``noise``.

.. math::

   \eta \sim \operatorname{Dirichlet}(\alpha,\ldots,\alpha),
   \qquad P'_a = (1-\varepsilon)P_a + \varepsilon\eta_a .

Smaller ``alpha`` concentrates more of the random mass on a few moves.
``noise`` determines how much influence that draw has. A zero mix makes
alpha irrelevant.

.. index:: temperature, visit counts, warm plies

With final child visits :math:`N_a`, the stored target :math:`\pi`
and the actual sampling distribution :math:`q` are

.. math::

   \pi_a=\frac{N_a}{\sum_b N_b}, \qquad
   q_a(\tau)=\frac{\pi_a^{1/\tau}}{\sum_b\pi_b^{1/\tau}}
   \quad (\tau>0) .

For 12 and four visits the stored target is (0.75, 0.25). Temperature
1 samples that distribution. Temperature 0.5 squares the proportions
and samples (0.90, 0.10). After ``warm_plies`` the app chooses the
largest visit count. Human play and benchmark agents use that greedy
choice throughout and omit noise. Temperature never rewrites the target.

.. _tactics:

.. index:: mate guard, tactical exercises, repetition penalty

Tactical exercises from self-play
---------------------------------

The mate guard checks legal moves at the root before simulations. If any
move gives checkmate, only mating moves compete for visits. Otherwise it
checks each reply for immediate mate. When at least one move survives,
the search excludes moves that lose on the next reply. A valid draw
ends play before a hypothetical reply. If every legal move loses, the
search retains them all. This check covers one reply and cannot solve
arbitrarily deep tactics.

Self-play can also multiply a returning move's prior by :math:`1-r`,
where :math:`r` is the repetition penalty. The check uses the full board
history, including positions visited before the current search. Surviving
priors are normalized after root noise and filtering. The draw rules
and rewards stay unchanged.

A position with a mating move or a choice between safe and unsafe replies
is tagged for practice. The training mask still contains **every legal
action**. Filtered moves receive zero visits. Completed self-play games
store the tagged ply indices alongside their usual visit targets and
outcomes. Older replay files without tags still supply ordinary samples.

.. index:: cross-entropy, mean squared error, gradient clipping, replay buffer

From completed game to training loss
-------------------------------------

For each saved position, the target :math:`z` is +1 if the player about
to move eventually wins, −1 if that player loses, and 0 on a draw.
For a White win, positions before White's moves have +1 and positions
before Black's moves have −1. A :ref:`valid draw <game-end>` still provides
policy targets and a value target of zero.

A batch of :math:`B` positions initially uses uniform draws **with replacement**
from the most recent replay window. A tactical fraction :math:`f` replaces
up to :math:`\lfloor B f\rfloor` draws with distinct tagged positions
sampled uniformly from that same window. Ordinary draws can also hit
tagged positions. For legal moves only, the mean policy
cross-entropy and value mean squared error are

.. math::

   \mathcal L_{\mathrm{policy}}
      = -\frac{1}{B}\sum_{i=1}^{B}\sum_{a\in L(s_i)}
             \pi_{ia}\log P_\theta(a\mid s_i),

.. math::

   \mathcal L_{\mathrm{value}}
      = \frac{1}{B}\sum_{i=1}^{B}(v_\theta(s_i)-z_i)^2,\qquad
   \mathcal L = \mathcal L_{\mathrm{policy}}+\mathcal L_{\mathrm{value}} .

For a single position with target (0.75, 0.25) and predicted policy
(0.60, 0.40), policy loss is about 0.612 using natural logarithms.
If the value prediction was +0.20 and the player won, value loss is
:math:`(0.20-1)^2=0.64`. The combined loss is about **1.252**.

Changing the simulation budget can change the distribution of visit targets.
A broader target can produce higher cross-entropy even when predicted
accurately. Judge strength with :doc:`held-out matches <ratings>`.

.. index:: AdamW, SGD, learning rate, optimizer

Weight updates
--------------

The trainer clears gradients, backpropagates the sum of losses and clips
the global gradient norm to ``clip``. A non-finite norm stops the update.
If a gradient has norm 5 and the cap is 1, all components are scaled
by approximately 0.2 before the optimizer processes them.

* **SGD** uses a learning rate :math:`\lambda` and weight decay
  :math:`d`. Without momentum its update is
  :math:`\theta\leftarrow\theta-\lambda(g+d\theta)` for clipped gradient
  :math:`g`.
* **AdamW** uses bias-corrected running estimates :math:`\hat m,\hat v`
  of the first and second gradient moments. It scales individual updates
  and applies weight decay separately.

.. math::

   \theta\leftarrow(1-\lambda d)\theta
      -\lambda\frac{\hat m}{\sqrt{\hat v}+\epsilon} .

Weight decay is configured on the optimizer. The two displayed losses
therefore exclude a separate penalty term. The step scheduler multiplies
the learning rate by 0.9 after each 10,000 optimizer updates.
See :ref:`optimizer-settings` for the distinction between updates and games.
