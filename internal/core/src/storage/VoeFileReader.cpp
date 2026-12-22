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

#include "storage/VoeFileReader.h"

#include <algorithm>
#include <cstring>
#include <folly/ScopeGuard.h>
#include <folly/memory/UninitializedMemoryHacks.h>
#include <limits>
#include <tuple>
#include <utility>
#include <variant>

#include "cachinglayer/LoadAdmissionController.h"
#include "common/EasyAssert.h"
#include "common/Utils.h"
#include "storage/Crc32cUtil.h"
#include "storage/EntryStreamUtils.h"
#include "storage/PluginLoader.h"
#include "storage/VoeFormat.h"

namespace milvus::storage {

static auto
AcquireVoeLoad(size_t bytes, const folly::CancellationToken& token) {
    auto& budget = cachinglayer::LoadAdmissionController::GetInstance();
    if (!budget.AcquireUntil({bytes, 1}, LoadSchedulingPriority::High, token)) {
        ThrowInfo(ErrorCode::FollyCancel, "VOE load admission cancelled");
    }
    return folly::makeGuard([&budget, bytes] { budget.Release({bytes, 1}); });
}

static void
ReadExactly(milvus::InputStream& input,
            size_t offset,
            void* data,
            size_t bytes,
            const folly::CancellationToken& token) {
    ThrowIfCancelled(token, "VOE read");
    const auto n = input.ReadAt(data, offset, bytes);
    ThrowIfCancelled(token, "VOE read");
    if (n != bytes) {
        ThrowInfo(ErrorCode::FileReadFailed,
                  "Short VOE read at {}: expected {}, got {}",
                  offset,
                  bytes,
                  n);
    }
}

VoeFileReader::VoeFileReader(OpenInput open, int64_t collection_id)
    : open_(std::move(open)), collection_id_(collection_id) {
}

void
VoeFileReader::Open(const folly::CancellationToken& token,
                    folly::FunctionRef<void(std::string&&)> consume) {
    std::shared_ptr<milvus::InputStream> input;
    {
        // ReadEntry acquires its own slot, so release this one first.
        auto slot = AcquireVoeLoad(0, token);
        ThrowIfCancelled(token, "VOE open");
        input = open_();
        AssertInfo(input, "Missing VOE input stream");
        const auto size = input->Size();
        if (size < MILVUS_V3_MAGIC_SIZE + MILVUS_V3_FOOTER_SIZE ||
            size > std::numeric_limits<int64_t>::max()) {
            ThrowInfo(ErrorCode::DataFormatBroken, "Invalid VOE file size");
        }
        char magic[MILVUS_V3_MAGIC_SIZE];
        ReadExactly(*input, 0, magic, sizeof(magic), token);
        if (std::memcmp(magic, MILVUS_V3_MAGIC, sizeof(magic)) != 0) {
            ThrowInfo(ErrorCode::DataFormatBroken, "Invalid VOE file magic");
        }
        std::tie(directory_, encryption_) =
            ReadIndexEntryDirectory(input, size, token);
    }
    if (encryption_) {
        cipher_ = PluginLoader::GetInstance().getCipherPlugin();
        if (!cipher_) {
            ThrowInfo(ErrorCode::ConfigInvalid, "Missing VOE cipher plugin");
        }
    }
    ReadEntry(directory_.At(MILVUS_V3_META_ENTRY_NAME), token, consume, input);
}

size_t
VoeFileReader::MemoryUsage() const {
    const auto& entries = directory_.Entries();
    size_t bytes = sizeof(*this) + entries.capacity() * sizeof(EntryMeta);
    if (encryption_) {
        bytes += encryption_->edek.size();
    }
    for (const auto& entry : entries) {
        bytes += entry.name.size();
        if (const auto* encrypted =
                std::get_if<EncryptedEntrySource>(&entry.source)) {
            bytes +=
                encrypted->slices.capacity() * sizeof(EncryptedSliceSource);
        }
    }
    return bytes;
}

std::string
VoeFileReader::ReadCell(size_t index,
                        const folly::CancellationToken& token) const {
    const auto& entries = directory_.Entries();
    AssertInfo(index < entries.size() && IsVoeDataEntry(entries[index].name),
               "Invalid VOE data entry index {}",
               index);
    std::string bytes;
    ReadEntry(
        entries[index], token, [&](auto&& data) { bytes = std::move(data); });
    return bytes;
}

void
VoeFileReader::ReadEntry(const EntryMeta& entry,
                         const folly::CancellationToken& token,
                         folly::FunctionRef<void(std::string&&)> consume,
                         std::shared_ptr<milvus::InputStream> input) const {
    const auto* encrypted = std::get_if<EncryptedEntrySource>(&entry.source);
    const bool single_slice = encrypted && encrypted->slices.size() == 1;
    size_t scratch = 0;
    size_t ciphertext_bytes = 0;
    if (encrypted) {
        size_t previous_end = 0;
        for (const auto& slice : encrypted->slices) {
            if (slice.remote_offset < previous_end ||
                slice.plaintext_bytes > kVoeSliceBytes) {
                ThrowInfo(ErrorCode::DataFormatBroken,
                          "Invalid encrypted VOE slice range or size");
            }
            previous_end = slice.remote_offset + slice.remote_bytes;
            ciphertext_bytes += slice.remote_bytes;
            // Decrypt materializes the full slice even if original_size
            // understates it. V3 ciphertext includes IV and tag bytes.
            const auto decrypted =
                std::max(slice.remote_bytes, slice.plaintext_bytes);
            scratch =
                std::max(scratch, SaturatingAdd(slice.remote_bytes, decrypted));
        }
    }
    // A single decrypted slice is the output. Only multiple slices need a copy.
    auto transient =
        single_slice ? scratch : SaturatingAdd(entry.plaintext_size, scratch);
    if (entry.name == MILVUS_V3_META_ENTRY_NAME) {
        // Estimate wire bytes, JSON and ranges as in LegacyIndexFileIO.
        const auto parse = SaturatingAdd(
            SaturatingMultiply(entry.plaintext_size, size_t{32}), size_t{4096});
        transient = std::max(transient, parse);
    }
    if (transient > std::numeric_limits<int64_t>::max()) {
        ThrowInfo(ErrorCode::DataFormatBroken, "Invalid VOE load size");
    }
    auto slot = AcquireVoeLoad(transient, token);
    ThrowIfCancelled(token, "VOE entry");
    if (!input) {
        input = open_();
        AssertInfo(input, "Missing VOE input stream");
    }
    // Consume or transfer the buffer before returning the load slot.
    std::string bytes;
    if (encrypted) {
        if (!single_slice) {
            // Never allocate from an unverified original_size alone.
            bytes.reserve(std::min(entry.plaintext_size, ciphertext_bytes));
        }
        for (const auto& slice : encrypted->slices) {
            auto data =
                std::make_unique_for_overwrite<uint8_t[]>(slice.remote_bytes);
            ReadExactly(*input,
                        slice.remote_offset,
                        data.get(),
                        slice.remote_bytes,
                        token);
            auto plain = CallVoeCipher("decrypt", [&] {
                auto decryptor = cipher_->GetDecryptor(
                    encryption_->ez_id, collection_id_, encryption_->edek);
                if (!decryptor) {
                    ThrowInfo(ErrorCode::ConfigInvalid,
                              "Missing VOE decryptor");
                }
                return decryptor->Decrypt(data.get(), slice.remote_bytes);
            });
            if (plain.size() != slice.plaintext_bytes) {
                ThrowInfo(ErrorCode::DataFormatBroken,
                          "Invalid VOE decrypted size");
            }
            if (single_slice) {
                bytes = std::move(plain);
            } else {
                bytes.append(plain);
            }
        }
    } else {
        const auto& plain = std::get<PlainEntrySource>(entry.source);
        folly::resizeWithoutInitialization(bytes, entry.plaintext_size);
        ReadExactly(
            *input, plain.remote_offset, bytes.data(), bytes.size(), token);
    }
    ThrowIfCancelled(token, "VOE entry");
    if (Crc32cValue(bytes.data(), bytes.size()) != entry.expected_crc) {
        ThrowInfo(ErrorCode::DataFormatBroken,
                  "CRC-32C mismatch for VOE entry '{}'",
                  entry.name);
    }
    consume(std::move(bytes));
}

}  // namespace milvus::storage
