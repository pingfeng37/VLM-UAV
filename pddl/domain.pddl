;; One request and one profile per problem. Goal: (done).
;; available means alive and reachable. Initialize it for each usable node.
;; The Python planner applies the failure budget and migration pruning.
(define (domain vlm-uav)
 (:requirements :strips :typing :negative-preconditions :non-deterministic)
 (:types node)
 (:constants bs - node)
 (:predicates (uav ?d - node) (available ?d - node) (capacity ?d - node)
              (weights ?d - node) (code ?d - node) (queued) (done)
              (low) (exhausted) (station-only))
 (:action execute-local
  :parameters (?d - node)
  :precondition (and (not (done)) (not (queued)) (uav ?d) (available ?d)
                     (capacity ?d) (weights ?d) (code ?d))
  :effect (oneof (done) (and (done) (low)) (not (available ?d))))
 (:action migrate-code
  :parameters (?d - node)
  :precondition (and (not (done)) (not (queued)) (available bs)
                     (uav ?d) (available ?d) (capacity ?d) (weights ?d) (not (code ?d)))
  :effect (oneof (code ?d) (not (available ?d))))
 (:action offload-station
  :parameters ()
  :precondition (and (not (done)) (not (queued)) (available bs) (not (exhausted)))
  :effect (oneof (done) (queued) (exhausted)))
 (:action retry-station-only
  :parameters ()
  :precondition (and (not (done)) (not (queued)) (available bs) (exhausted) (station-only))
  :effect (oneof (done) (queued) (exhausted)))
 (:action bs-process
  :parameters ()
  :precondition (and (available bs) (queued) (not (done)))
  :effect (and (done) (not (queued)))))
