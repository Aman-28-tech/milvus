// Licensed to the LF AI & Data foundation under one
// or more contributor license agreements. See the NOTICE file
// distributed with this work for additional information
// regarding copyright ownership. The ASF licenses this file
// to you under the Apache License, Version 2.0 (the
// "License"); you may not use this file except in compliance
// with the License. You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string>

#include "folly/CancellationToken.h"
#include "folly/Function.h"
#include "storage/IndexEntryFormat.h"

namespace milvus::storage {

namespace plugin {
class ICipherPlugin;
}

// A V3 file shared by the group's streams. Only the entry locations and
// encryption context survive Open. The column cache owns decoded Cells.
class VoeFileReader {
 public:
    // Captures must outlive the last Cell. Reads may reopen the file concurrently.
    using OpenInput = std::function<std::shared_ptr<milvus::InputStream>()>;

    VoeFileReader(OpenInput open, int64_t collection_id);

    void
    Open(const folly::CancellationToken& token,
         folly::FunctionRef<void(std::string&&)> consume);

    const IndexEntryDirectory&
    Directory() const& {
        return directory_;
    }
    const IndexEntryDirectory&
    Directory() const&& = delete;

    size_t
    MemoryUsage() const;

    std::string
    ReadCell(size_t index, const folly::CancellationToken& token) const;

 private:
    // Call the consumer synchronously while the load slot is held.
    void
    ReadEntry(const EntryMeta& entry,
              const folly::CancellationToken& token,
              folly::FunctionRef<void(std::string&&)> consume,
              std::shared_ptr<milvus::InputStream> input = {}) const;

    const OpenInput open_;
    const int64_t collection_id_;
    IndexEntryDirectory directory_;
    std::optional<IndexFileEncryption> encryption_;
    std::shared_ptr<plugin::ICipherPlugin> cipher_;
};

}  // namespace milvus::storage
