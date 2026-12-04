/*
 * Copyright DataStax, Inc.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
package io.github.jbellis.jvector.disk;

import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

import java.io.IOException;
import java.lang.reflect.Constructor;
import java.nio.file.Files;
import java.nio.file.Path;

/**
 * Factory for creating ReaderSupplier instances.
 */
public class ReaderSupplierFactory {
    private static final Logger LOG = LoggerFactory.getLogger(ReaderSupplierFactory.class);
    private static final String MEMORY_SEGMENT_READER_CLASSNAME = "io.github.jbellis.jvector.disk.MemorySegmentReader$Supplier";
    private static final String MMAP_READER_CLASSNAME = "io.github.jbellis.jvector.example.util.MMapReader$Supplier";

    /**
     * Private constructor to prevent instantiation.
     */
    private ReaderSupplierFactory() {
    }

    /**
     * Opens a ReaderSupplier for the given path.
     * @param path the path to open
     * @return a ReaderSupplier for the path
     * @throws IOException if an I/O error occurs
     */
    public static ReaderSupplier open(Path path) throws IOException {
        // Prefer MemorySegmentReader, which is compiled for Java 22. Older runtimes skip it: a flattened jar can
        // expose the class outside META-INF/versions, and loading it would throw UnsupportedClassVersionError.
        if (Runtime.version().feature() >= 22) {
            try {
                var supplierClass = Class.forName(MEMORY_SEGMENT_READER_CLASSNAME);
                Constructor<?> ctor = supplierClass.getConstructor(Path.class);
                return (ReaderSupplier) ctor.newInstance(path);
            } catch (Exception | LinkageError e) {
                LOG.warn("MemorySegmentReaderSupplier not available, falling back to MMapReaderSupplier. Reason: {}: {}",
                        e.getClass().getName(), e.getMessage());
            }
        }

        try {
            // fall back to MMapReader (requires a 3rd party linux-only native mmap library that is only included
            // in the build with jvector-example; this allows Bench to not embarrass us on older JDKs)
            var supplierClass = Class.forName(MMAP_READER_CLASSNAME);
            Constructor<?> ctor = supplierClass.getConstructor(Path.class);
            return (ReaderSupplier) ctor.newInstance(path);
        } catch (Exception | LinkageError e) {
            LOG.warn("MMapReaderSupplier not available, falling back to MappedChunkReader. More details available at level DEBUG.");
            LOG.debug("MMapReaderSupplier instantiation exception:", e);

            // finally, fall back to MappedChunkReader
            return new MappedChunkReader.Supplier(path);
        }
    }
}
