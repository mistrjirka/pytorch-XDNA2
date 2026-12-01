#pragma once

#include "program_coordination.h"
#include <cerrno>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <fcntl.h>
#include <functional>
#include <future>
#include <mutex>
#include <spawn.h>
#include <sstream>
#include <sys/wait.h>
#include <thread>
#include <tuple>
#include <unistd.h>

extern char** environ;
namespace program_build {

struct Exit {
  int status;
  bool success() const { return WIFEXITED(status) && WEXITSTATUS(status) == 0; }
};

// No shell and no fork. A fork can move this process's pinned XRT pages
// through copy-on-write, leaving the device reading their former contents.
inline Exit spawn_compiler(const std::vector<std::string>& command, int log_fd) {
  if (command.empty() || command.front().empty() || log_fd <= STDERR_FILENO)
    throw std::invalid_argument("compiler command needs an executable and an owned log descriptor");
  std::vector<char*> argv;
  for (const auto& value : command) {
    if (value.find('\0') != std::string::npos) throw std::invalid_argument("compiler argument contains a NUL byte");
    argv.push_back(const_cast<char*>(value.c_str()));
  }
  argv.push_back(nullptr);
  posix_spawn_file_actions_t actions;
  int error = posix_spawn_file_actions_init(&actions);
  if (error) throw std::runtime_error(std::string("cannot prepare compiler child: ") + std::strerror(error));
  struct Actions {
    posix_spawn_file_actions_t* value;
    ~Actions() { posix_spawn_file_actions_destroy(value); }
  } cleanup{&actions};
  error = posix_spawn_file_actions_adddup2(&actions, log_fd, STDOUT_FILENO);
  if (!error) error = posix_spawn_file_actions_adddup2(&actions, log_fd, STDERR_FILENO);
  if (!error) error = posix_spawn_file_actions_addclose(&actions, log_fd);
  if (error) throw std::runtime_error(std::string("cannot redirect compiler output: ") + std::strerror(error));
  pid_t child;
  error = posix_spawnp(&child, argv[0], &actions, nullptr, argv.data(), environ);
  if (error) throw std::runtime_error(std::string("cannot start compiler: ") + std::strerror(error));
  int status;
  pid_t waited;
  do { waited = waitpid(child, &status, 0); } while (waited < 0 && errno == EINTR);
  if (waited < 0) throw std::runtime_error(std::string("cannot wait for compiler: ") + std::strerror(errno));
  return {status};
}

struct Compiler {
  std::filesystem::path root;
  std::string source;
  std::vector<std::string> command;
};
struct Image { program_partition::Requirement needs; };
using Work = std::variant<Image, program_stream::Stream>;
struct Job {
  Compiler compiler;
  program_stream::Catalogue catalogue;
  std::string request;
  Work work;
};

inline std::optional<program_coordination::Cached> completed(const Job& job) {
  const auto* stream = std::get_if<program_stream::Stream>(&job.work);
  auto proposals = stream ? program_coordination::propose({*stream}, job.catalogue)
      : program_coordination::propose_requirements({std::get<Image>(job.work).needs}, job.catalogue);
  auto cache = program_coordination::load_cache(job.compiler.root, job.compiler.source, job.catalogue, proposals);
  const auto found = cache.find(job.request);
  if (found == cache.end()) return std::nullopt;
  if (stream && std::holds_alternative<program_outcome::Image>(found->second.outcome.result)) {
    const auto key = job.catalogue.compiler_key(*stream);
    if (!std::filesystem::is_regular_file(found->second.directory / (key + ".bin")) ||
        (stream->family == "conv4_adam" && !std::filesystem::is_regular_file(found->second.directory / (key + ".controls"))))
      return std::nullopt;
  }
  return found->second;
}

inline program_coordination::Cached compile(const Job& job) {
  if (job.request.empty() || job.request.size() > program_outcome::kMaxRequestBytes ||
      !program_outcome::identity(job.compiler.source) || job.compiler.root.empty())
    throw std::invalid_argument("invalid source-bound compiler job");
  std::vector<std::string> options;
  std::string family = "image";
  if (const auto* seed = std::get_if<program_stream::Stream>(&job.work)) {
    if (seed->key.empty() || std::filesystem::path(seed->key).filename() != seed->key || seed->key == "." ||
        seed->key == ".." || seed->key.find('\0') != std::string::npos)
      throw std::invalid_argument("invalid compiler stream key");
    job.catalogue.select(*seed);
    family = seed->family;
    std::istringstream arguments(seed->compiler_arguments());
    std::string flag, value;
    while (arguments >> flag) {
      if (flag.size() < 3 || flag.substr(0, 2) != "--" || !(arguments >> value) || value.substr(0, 2) == "--")
        throw std::invalid_argument("compiler stream arguments must be flat flag/value pairs");
      options.insert(options.end(), {flag, value});
    }
    if (options.empty()) throw std::invalid_argument("compiler seed needs stream arguments");
  } else if (job.catalogue.request_json(std::get<Image>(job.work).needs) != job.request) {
    throw std::invalid_argument("compiler image requirements differ from canonical request");
  }
  if (auto cached = completed(job)) return *cached;
  if (job.compiler.command.empty()) throw std::runtime_error("program compiler is not configured");
  auto command = job.compiler.command;
  command.insert(command.end(), {"--out", job.compiler.root.string(), "--request", job.request, family});
  command.insert(command.end(), options.begin(), options.end());
  const auto directory = job.compiler.root / job.compiler.source;
  std::filesystem::create_directories(directory);
  auto pattern = (directory / "build-XXXXXX.log").string();
  std::vector<char> name(pattern.begin(), pattern.end());
  name.push_back('\0');
  int descriptor = mkstemps(name.data(), 4);
  if (descriptor < 0) throw std::runtime_error(std::string("cannot create compiler log: ") + std::strerror(errno));
  if (descriptor <= STDERR_FILENO) {
    const int copy = fcntl(descriptor, F_DUPFD_CLOEXEC, STDERR_FILENO + 1);
    const int error = errno;
    close(descriptor);
    if (copy < 0) throw std::runtime_error(std::string("cannot retain compiler log: ") + std::strerror(error));
    descriptor = copy;
  }
  struct Log {
    int descriptor;
    ~Log() { close(descriptor); }
  } log{descriptor};
  if (fcntl(descriptor, F_SETFD, FD_CLOEXEC) < 0)
    throw std::runtime_error(std::string("cannot protect compiler log descriptor: ") + std::strerror(errno));
  const auto child = spawn_compiler(command, descriptor);
  auto result = completed(job);
  // A verified conflict is the only expected nonzero compiler result. A
  // signal or ordinary error cannot become a partition boundary.
  if (!WIFEXITED(child.status) || !result ||
      (!child.success() && !std::holds_alternative<program_partition::Rejected>(result->outcome.result)))
  {
    std::string reason = WIFSIGNALED(child.status) ? "child killed by signal " + std::to_string(WTERMSIG(child.status)) :
        WIFEXITED(child.status) ? "child exit " + std::to_string(WEXITSTATUS(child.status)) :
        "unexpected child wait status " + std::to_string(child.status);
    if (!result) {
      reason += "; cache did not accept a result for request " + job.request;
      if (const auto* stream = std::get_if<program_stream::Stream>(&job.work))
        reason += "; expected stream " + job.catalogue.compiler_key(*stream) + ".bin";
    } else reason += "; verified outcome does not permit this child status";
    const auto line = "native validation: " + reason + "\n";
    (void)::write(descriptor,line.data(),line.size());
    throw std::runtime_error("program compiler failed: " + reason + ". See " + std::string(name.data()));
  }
  return *result;
}

// The digest is only a filename index; a read compares the complete
// schedule signature before using any assignment. Bump the directory version
// when a planner policy change must discard previously checked choices.
inline std::filesystem::path assignment_path(const Compiler& compiler, const std::string& signature) {
  uint64_t hash = 14695981039346656037ull;
  for (unsigned char byte : signature) hash = (hash ^ byte) * 1099511628211ull;
  return compiler.root / compiler.source / "assignments-v1" / std::to_string(hash);
}

inline std::string read_assignment(const std::filesystem::path& path, const std::string& signature, size_t count) {
  std::ifstream input(path, std::ios::binary);
  std::string header(signature.size(), '\0'), assignment(count * 16, '\0');
  if (!input.read(header.data(), header.size()) || header != signature ||
      !input.read(assignment.data(), assignment.size()) || input.peek() != std::char_traits<char>::eof()) return {};
  return assignment;
}

inline void publish_assignment(const std::filesystem::path& path, const std::string& bytes) {
  // Optional metadata: a read-only cache can still reuse verified artifacts.
  // Interrupted or concurrent writers cannot publish a partial assignment.
  std::error_code error;
  std::filesystem::create_directories(path.parent_path(), error);
  if (error) return;
  auto temporary = path.string() + ".XXXXXX";
  const int fd = mkostemp(temporary.data(), O_CLOEXEC);
  if (fd < 0) return;
  size_t offset = 0;
  while (offset < bytes.size()) {
    const auto written = ::write(fd, bytes.data() + offset, bytes.size() - offset);
    if (written < 0 && errno == EINTR) continue;
    if (written <= 0) break;
    offset += size_t(written);
  }
  if (close(fd) == 0 && offset == bytes.size()) std::filesystem::rename(temporary, path, error);
  std::filesystem::remove(temporary, error);
}

enum class Completion { Ready, Conflict, Failed };
struct Observer {
  std::function<void()> queued;
  std::function<void(Completion)> completed;
};

// Jobs retain all compiler/canonical/source inputs. No worker enters Python
// or loads an NPU context. The supplied compiler also owns the shared build slot.
class Service {
 public:
  using Compile = std::function<program_coordination::Cached(const Job&)>;

  program_coordination::Plan prepare(const program_stream::StreamList& streams,
                                     const program_stream::Catalogue& catalogue,
                                     const std::vector<bool>& cuts = {}) {
    auto plan = prepare_proposals(program_coordination::propose(streams, catalogue, cuts), catalogue);
    if (auto* ready = std::get_if<program_partition::Ready>(&plan.choice.result)) {
      std::vector<std::pair<std::string, program_stream::Stream>> selected;
      for (size_t i = 0; i < streams.size(); ++i)
        selected.emplace_back(plan.choice.candidates.at(ready->programs.at(i)).identity, streams[i]);
      lower_selected(selected, catalogue, plan.cached);
    }
    return plan;
  }

  // Lowers actual streams onto images a whole-step choice already selected.
  void lower_selected(const std::vector<std::pair<std::string, program_stream::Stream>>& selected,
                      const program_stream::Catalogue& catalogue,
                      const std::map<std::string, program_coordination::Cached>& images) {
    std::vector<std::pair<Job, Future>> jobs;
    for (const auto& [canonical, stream] : selected) {
      Job job{compiler_, catalogue, canonical, stream};
      auto current = completed(job);
      if (current) require_image(*current, images.at(canonical));
      else jobs.emplace_back(job, request(job));
    }
    for (auto& [job, result] : jobs) {
      result.get();
      const auto current = completed(job);
      if (!current) throw std::runtime_error("selected stream disappeared during compilation");
      require_image(*current, images.at(job.request));
    }
  }

  program_coordination::Plan prepare_images(const std::vector<program_partition::Requirement>& requirements,
                                            const program_stream::Catalogue& catalogue,
                                            const std::vector<bool>& cuts = {}) {
    return prepare_proposals(program_coordination::propose_requirements(requirements, catalogue, cuts), catalogue);
  }

  program_coordination::Plan prepare_proposals(program_coordination::Proposals proposals,
                                               const program_stream::Catalogue& catalogue) {
    const auto signature = program_coordination::schedule_signature(proposals, catalogue);
    const auto path = assignment_path(compiler_, signature);
    const auto previous = read_assignment(path, signature, proposals.stages.size());
    for (;;) {
      auto plan = program_coordination::coordinate(proposals, catalogue, compiler_.root, compiler_.source, previous);
      if (plan.builds.empty()) {
        if (auto* ready = std::get_if<program_partition::Ready>(&plan.choice.result); ready && !proposals.stages.empty()) {
          std::string assignment;
          for (const auto offset : proposals.offsets) {
            const auto& canonical = plan.choice.candidates.at(ready->programs.at(offset)).identity;
            assignment += plan.cached.at(canonical).outcome.request_identity;
          }
          if (assignment != previous) publish_assignment(path, signature + assignment);
        }
        return plan;
      }
      std::vector<std::pair<Job, Future>> jobs;
      for (const auto& build : plan.builds) {
        Job job{compiler_, catalogue, build.request, Image{plan.proposals.requests.at(build.request).needs}};
        jobs.emplace_back(job, request(job));
      }
      for (auto& [job, result] : jobs) {
        result.get();
        if (!completed(job)) throw std::runtime_error("compiler image disappeared after completion");
      }
    }
  }

  Service(Compiler compiler, size_t workers, Compile compile_job = compile, Observer observer = {})
      : compiler_(std::move(compiler)), compile_(std::move(compile_job)), observer_(std::move(observer)), max_workers_(workers) {
    if (!workers || !compile_ || compiler_.root.empty() || !program_outcome::identity(compiler_.source))
      throw std::invalid_argument("compiler service needs source-bound configuration and workers");
    workers_.reserve(workers);
  }
  Service(const Service&) = delete;
  Service& operator=(const Service&) = delete;
  ~Service() { stop(); }

 private:
  using Key = std::tuple<std::string, std::string, std::string, std::string>;
  using Future = std::shared_future<void>;
  using Jobs = std::map<Key, Future>;
  struct Pending {
    Job job;
    std::promise<void> promise;
    Jobs::iterator entry;
  };
  Compiler compiler_;
  Compile compile_;
  Observer observer_;
  std::mutex mutex_;
  std::condition_variable ready_;
  std::deque<Pending> pending_;
  // Keep failed attempts and completed stream jobs (so a missing stream is
  // reported, not silently rebuilt). Only the status is retained; callers
  // still check disk for independently validated artifacts before requesting.
  Jobs jobs_;
  std::vector<std::thread> workers_;
  bool stopping_ = false;
  size_t max_workers_;

  static void require_image(const program_coordination::Cached& current, const program_coordination::Cached& selected) {
    const auto* image = std::get_if<program_outcome::Image>(&current.outcome.result);
    if (!image || image->static_identity != std::get<program_outcome::Image>(selected.outcome.result).static_identity)
      throw std::runtime_error("selected program changed during compilation");
  }

  Future request(Job job) {
    const auto* stream = std::get_if<program_stream::Stream>(&job.work);
    Key key{job.request, stream ? stream->family : "", stream ? stream->key : "", stream ? stream->compiler_arguments() : ""};
    std::lock_guard<std::mutex> lock(mutex_);
    if (stopping_) throw std::logic_error("compiler queue is stopping");
    const auto known = jobs_.find(key);
    if (known != jobs_.end()) return known->second;
    std::promise<void> promise;
    auto result = promise.get_future().share();
    const auto entry = jobs_.emplace(std::move(key), result).first;
    try { pending_.push_back({std::move(job), std::move(promise), entry}); }
    catch (...) { jobs_.erase(entry); throw; }
    // Warm caches need no worker threads. Grow only as real jobs arrive.
    try {
      if (workers_.size() < max_workers_) workers_.emplace_back([this] { work(); });
      if (observer_.queued) observer_.queued();
    } catch (...) {
      pending_.pop_back();
      jobs_.erase(entry);
      throw;
    }
    ready_.notify_one();
    return result;
  }
  void work() {
    for (;;) {
      auto pending = take();
      if (!pending) return;
      std::optional<program_coordination::Cached> value;
      std::exception_ptr failure;
      try { value = compile_(pending->job); }
      catch (...) { failure = std::current_exception(); }
      const auto outcome = failure ? Completion::Failed
          : std::holds_alternative<program_partition::Rejected>(value->outcome.result) ? Completion::Conflict : Completion::Ready;
      try { if (observer_.completed) observer_.completed(outcome); }
      catch (...) { if (!failure) failure = std::current_exception(); }
      std::lock_guard<std::mutex> lock(mutex_);
      if (failure) pending->promise.set_exception(failure);
      else {
        pending->promise.set_value();
        // Successful image jobs are revalidated from disk and may be rebuilt.
        if (std::holds_alternative<Image>(pending->job.work)) jobs_.erase(pending->entry);
      }
    }
  }
  std::optional<Pending> take() {
    std::unique_lock<std::mutex> lock(mutex_);
    ready_.wait(lock, [&] { return stopping_ || !pending_.empty(); });
    if (pending_.empty()) return std::nullopt;
    auto next = std::move(pending_.front());
    pending_.pop_front();
    return next;
  }
  void stop() {
    {
      std::lock_guard<std::mutex> lock(mutex_);
      stopping_ = true;
    }
    ready_.notify_all();
    for (auto& worker : workers_) worker.join();
  }
};

}  // namespace program_build
