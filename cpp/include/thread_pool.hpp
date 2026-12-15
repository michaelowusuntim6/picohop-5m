#pragma once

#include <functional>
#include <string>
#include <vector>
#include <pthread.h>

namespace picohop {

// A candidate CPU affinity configuration for the thread pool.
struct AffinityCandidate {
    std::string name;
    int threads;
    std::vector<int> cpus;  // empty => let the OS schedule (unpinned)
};

// Persistent pthread pool (no per-operation thread creation). The i5-3210M
// has 2 physical cores / 4 logical threads; beyond 4 workers, sync overhead
// dominates. Uses a condition-variable queue (Pthreads tutorial pattern:
// https://randu.org/tutorials/threads) with a static partitioner.
//
// When a non-empty `cpus` set is passed, worker i is pinned to
// cpus[i % cpus.size()] and the pool runs one worker per CPU (the calling
// thread waits). Without an explicit set the pool keeps the faster
// calling-thread-participates scheduling and lets the OS place threads.
class ThreadPool {
public:
    explicit ThreadPool(int threads = 4, const std::vector<int> cpus = {});
    ~ThreadPool();

    ThreadPool(const ThreadPool&) = delete;
    ThreadPool& operator=(const ThreadPool&) = delete;

    // Calls fn(begin, end) on disjoint ranges covering [0, total).
    void parallel_for(int total, const std::function<void(int, int)>& fn);
    int size() const { return static_cast<int>(workers_.size()); }

    // Topology-derived candidates from /sys (physical-core pinning, all
    // logical CPUs, same-core SMT, and an unpinned reference). `max_threads`
    // caps the pool size (the all-CPU candidate is clamped to it).
    static std::vector<AffinityCandidate> affinity_candidates(int max_threads);

    // Pin the calling thread to one CPU. Returns false when the CPU is invalid
    // or the syscall fails.
    static bool pin_self(int cpu);

    // Group logical CPUs by physical core (outer) and package. Empty on
    // non-Linux or when /sys topology is unavailable.
    static std::vector<std::vector<int>> physical_cores();

private:
    struct Job {
        const std::function<void(int, int)>* fn;
        int begin;
        int end;
    };
    struct StartArg {
        ThreadPool* pool;
        int index;
    };

    void worker_loop();
    void pin_worker(int index);

    pthread_mutex_t mu_;
    pthread_cond_t cv_;
    pthread_cond_t done_cv_;
    std::vector<Job> queue_;
    std::vector<pthread_t> workers_;
    std::vector<StartArg> start_args_;
    std::vector<int> worker_cpus_;
    size_t pending_ = 0;
    bool stop_ = false;
    bool main_participates_ = true;
};

}  // namespace picohop
