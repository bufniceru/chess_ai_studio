Chess AI Studio
===============

Train a chess network from its own games, play a saved version and measure
how it performs against Stockfish. This manual covers version |release|.

.. container:: studio-start

   **Already training your first 1,000 games?**

   Let the scheduled evaluation finish. If Stockfish is missing,
   :ref:`retry the pending match <benchmark-errors>` when it is available.
   Choose :guilabel:`Training` → :guilabel:`Continue latest` to keep
   learning from the same model.
   With the starter defaults the next session takes you to 2,000 games.
   To try tactical replay or change the device, preview
   :ref:`Improve latest <improve-latest>` before starting the next session.

.. container:: studio-links

   :doc:`Start training <setup>`

   :doc:`Choose parameters <parameters>`

   :doc:`Play your model <play>`

   :doc:`Read a benchmark <evaluation>`

What happens to a position?
---------------------------

.. container:: studio-flow

   .. container:: stage

      **01 · Search**

      The network suggests moves. Tree search tests them.

   .. container:: stage

      **02 · Learn**

      Visits and the final result become training targets.

   .. container:: stage

      **03 · Measure**

      A frozen checkpoint plays a separate match.

Only completed self-play games supply learning targets. Stockfish and human
games stay separate. A model can learn to fit its own data while still
losing to every reference opponent.

.. toctree::
   :caption: Using the studio
   :maxdepth: 1

   setup
   training
   evaluation
   play

.. toctree::
   :caption: How it works
   :maxdepth: 1

   architecture
   representation
   learning
   ratings

.. toctree::
   :caption: Reference
   :maxdepth: 1

   parameters
   cli
   troubleshooting

Use the sidebar search to find a control such as **warm plies** or a
concept such as **promotion**. The :ref:`genindex` lists key terms.
