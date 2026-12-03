;; FOND action model of Table 1 (IPC-2008 FOND syntax, oneof effects).
;; The counter-augmented problem P_K of Theorem 1 is built from this domain by
;; reliable_vlm/planner.py; this file documents the same model in PDDL form.
(define (domain uav-vlm-collab)
  (:requirements :strips :typing :negative-preconditions :non-deterministic)
  (:types task node profile)
  (:constants bs - node)
  (:predicates
    (has_capacity ?d - node ?m - profile)
    (code_loaded ?d - node ?m - profile)
    (weights_loaded ?d - node ?m - profile)
    (profile_ready ?d - node ?m - profile)      ; Eq. (4)
    (uses ?t - task ?m - profile)
    (dead ?d - node)
    (network_congested ?d - node)
    (bs_exhausted)
    (task_queued ?t - task ?d - node)
    (task_completed ?t - task)
    (perception_low ?t - task))

  (:action EXECUTE_LOCAL
    :parameters (?t - task ?d - node ?m - profile)
    :precondition (and (uses ?t ?m) (has_capacity ?d ?m) (profile_ready ?d ?m)
                       (not (dead ?d)) (not (network_congested ?d)))
    :effect (oneof (and (task_completed ?t) (not (perception_low ?t)))
                   (and (task_completed ?t) (perception_low ?t))
                   (dead ?d)))                                     ; F: node failure (F1/F2)

  ;; edge-deployable profiles: rejection also congests the BS for the episode
  (:action OFFLOAD_STATION
    :parameters (?t - task)
    :precondition (not (network_congested bs))
    :effect (oneof (task_completed ?t)
                   (task_queued ?t bs)
                   (and (bs_exhausted) (network_congested bs))))   ; F: rejection (F3)

  (:action BS_PROCESS
    :parameters (?t - task)
    :precondition (task_queued ?t bs)
    :effect (and (not (task_queued ?t bs)) (task_completed ?t)))

  (:action MIGRATE_CODE
    :parameters (?m - profile ?s - node ?d - node)
    :precondition (and (code_loaded ?s ?m) (weights_loaded ?d ?m)
                       (not (network_congested ?d)) (not (dead ?d)))
    :effect (oneof (and (code_loaded ?d ?m) (profile_ready ?d ?m))
                   (network_congested ?d))))                       ; F: transfer failure (F1)
