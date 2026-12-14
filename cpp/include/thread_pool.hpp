#pragma once

#include <functional>
#include <vector>
#include <pthread.h>

namespace picohop {

// Persistent pthread pool (no per-operation thread creation). The i5-3210M
// has 2 physical cores / 4 logical threads; beyond 4 workers, sync overhead
// dominates. Uses a condition-variable queue (Pthreads tutorial pattern:
// https://randu.org/tutorials/threads) with a static partitioner.
class ThreadPool {
public:
    explicit ThreadPool(int threads = 4);
    ~ThreadPool();

    ThreadPool(const ThreadPool&) = delete;
    ThreadPool& operator=(const ThreadPool&) = delete;

    // Calls fn(begin, end) on disjoint ranges covering [0, total).
    void parallel_for(int total, const std::function<void(int, int)>& fn);
    int size() const { return static_cast<int>(workers_.size()); }

private:
    struct Job {
        const std::function<void(int, int)>* fn;
        int begin;
        int end;
    };

    void worker_loop();

    pthread_mutex_t mu_;
    pthread_cond_t cv_;
    pthread_cond_t done_cv_;
    std::vector<Job> queue_;
    std::vector<pthread_t> workers_;
    size_t pending_ = 0;
    bool stop_ = false;
};

}  // namespace picohop
