/** OHIF v3.13 configuration for the radion stack.
 *
 * Same-origin: the gateway serves the viewer at / and proxies /dicom-web and
 * /wado to Orthanc, so no CORS is involved at all.
 *
 * Notes that cost real debugging time, recorded here so nobody repeats it:
 * - Orthanc does not support `includefield=all`, hence qidoSupportsIncludeField.
 * - Orthanc must serve full metadata or SEG/SR hydration in OHIF fails.
 * - `routerBasename: null` because we serve at the origin root.
 */
window.config = {
  routerBasename: null,
  showStudyList: true,
  extensions: [],
  modes: [],
  showWarningMessageForCrossOrigin: true,
  showCPUFallbackMessage: true,
  showLoadingIndicator: true,
  strictZSpacingForVolumeViewport: true,
  studyPrefetcher: {
    enabled: true,
    displaySetsCount: 2,
    maxNumPrefetchRequests: 10,
    order: 'closest',
  },
  defaultDataSourceName: 'radion',
  dataSources: [
    {
      namespace: '@ohif/extension-default.dataSourcesModule.dicomweb',
      sourceName: 'radion',
      configuration: {
        friendlyName: 'radion archive (Orthanc)',
        name: 'radion',
        wadoUriRoot: '/wado',
        qidoRoot: '/dicom-web',
        wadoRoot: '/dicom-web',
        qidoSupportsIncludeField: false,
        supportsReject: false,
        imageRendering: 'wadors',
        thumbnailRendering: 'wadors',
        enableStudyLazyLoad: true,
        supportsFuzzyMatching: false,
        supportsWildcard: true,
        omitQuotationForMultipartRequest: true,
      },
    },
  ],
  // Hide the upload button: this deployment is read-only from the viewer's
  // perspective. Results are written by the analysis pipeline, not by hand.
  hotkeys: [
    { commandName: 'incrementActiveViewport', label: 'Next Image', keys: ['ArrowRight'] },
    { commandName: 'decrementActiveViewport', label: 'Previous Image', keys: ['ArrowLeft'] },
  ],
};
