#include "thread_pool.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>

namespace picohop {

ThreadPool::ThreadPool(int threads) {
    if (threads < 1) threads = 1;
    pthread_mutex_init(&mu_, nullptr);
    pthread_cond_init(&cv_, nullptr);
    pthread_cond_init(&done_cv_, nullptr);
    workers_.resize(static_cast<size_t>(threads));
    for (int i = 0; i < threads; ++i) {
        pthread_create(&workers_[static_cast<size_t>(i)], nullptr,
                       [](void* p) -> void* {
                           static_cast<ThreadPool*>(p)->worker_loop();
                           return nullptr;
                       }, this);
    }
}

ThreadPool::~ThreadPool() {
    pthread_mutex_lock(&mu_);
    stop_ = true;
    pthread_cond_broadcast(&cv_);
    pthread_mutex_unlock(&mu_);
    for (pthread_t t : workers_) pthread_join(t, nullptr);
    pthread_cond_destroy(&done_cv_);
    pthread_cond_destroy(&cv_);
    pthread_mutex_destroy(&mu_);
}

void ThreadPool::worker_loop() {
    for (;;) {
        pthread_mutex_lock(&mu_);
        while (queue_.empty() && !stop_) pthread_cond_wait(&cv_, &mu_);
        if (stop_ && queue_.empty()) { pthread_mutex_unlock(&mu_); return; }
        const Job job = queue_.back();
        queue_.pop_back();
        pthread_mutex_unlock(&mu_);

        job.fn->operator()(job.begin, job.end);

        pthread_mutex_lock(&mu_);
        if (--pending_ == 0) pthread_cond_signal(&done_cv_);
        pthread_mutex_unlock(&mu_);
    }
}

void ThreadPool::parallel_for(int total, const std::function<void(int, int)>& fn) {
    if (total <= 0) return;
    const int nworkers = static_cast<int>(workers_.size());
    if (nworkers <= 1) { fn(0, total); return; }
    const int chunks = std::min(nworkers, total);
    if (chunks <= 1) { fn(0, total); return; }
    // Run one chunk on the calling thread to avoid wasting it on cond_wait.
    pthread_mutex_lock(&mu_);
    pending_ = static_cast<size_t>(chunks - 1);
    queue_.clear();
    queue_.reserve(static_cast<size_t>(chunks - 1));
    for (int i = chunks - 1; i >= 1; --i) {
        const int b = static_cast<int>(static_cast<int64_t>(i) * total / chunks);
        const int e = static_cast<int>(static_cast<int64_t>(i + 1) * total / chunks);
        queue_.push_back(Job{&fn, b, e});
    }
    pthread_cond_broadcast(&cv_);
    pthread_mutex_unlock(&mu_);

    const int b0 = 0;
    const int e0 = static_cast<int>(static_cast<int64_t>(1) * total / chunks);
    fn(b0, e0);

    pthread_mutex_lock(&mu_);
    while (pending_ != 0) pthread_cond_wait(&done_cv_, &mu_);
    pthread_mutex_unlock(&mu_);
}

}  // namespace picohop
